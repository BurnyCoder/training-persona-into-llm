"""
Memory-safe merged top-K (K=256) and chunked full-vocabulary KL divergence kernels.

Global context:
    Implements the token-level Reverse KL and Forward KL formulation from Microsoft Research's
    On-Policy Context Distillation (`microsoft/LMOps/opcd`, Ye et al. 2026) with left-shifted
    autoregressive alignment (`logits[:, -R - 1 : -1]`) fixing the unshifted mask edge case observed
    in `AlexanderDetkov/Prompt-Baking/train_loop.py#L231`.
    The KL used in training is TRUNCATED: it is renormalized over the merged top-K union S of student
    and teacher indices, so it is a biased estimate of the full-vocabulary KL (it equals it only when
    p(S) = q(S) = 1). This corresponds to the upstream NON-default flags `kl_merge_indice=True,
    kl_renorm_topk=True` (upstream defaults are both False: `opcd/verl/verl/trainer/config/
    ppo_trainer.yaml` L230-234). `merged_support_mass` reports p(S), q(S) so the truncation is logged.
    Memory: `forward_response_logits` passes `logits_to_keep=R+1`, so only the R+1 response-predicting
    positions are projected onto the 248,320-token vocabulary (bf16 R x V, ~122 MiB at R=256); the
    float32 log-softmax is computed in 64-position chunks (~61 MiB each), but autograd keeps every
    chunk's activations for the backward pass, so peak logit memory is O(R x V), not a fixed 64 MiB.

Grounded in:
    - Microsoft OPCD `core_algos.py#L854-875`:
      https://github.com/microsoft/LMOps/blob/main/opcd/verl/verl/trainer/ppo/core_algos.py
    - Microsoft OPCD `dp_actor.py#L292-375`:
      https://github.com/microsoft/LMOps/blob/main/opcd/verl/verl/workers/actor/dp_actor.py
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


PAD_LOGPROB_FILL = -1e20
PAD_LOGPROB_THRESHOLD = -1e15


def slice_response_predicting_logits(
    logits: torch.Tensor,
    response_length: int,
) -> torch.Tensor:
    """
    Slice causal LM logits at positions predicting the last `response_length` tokens.

    Local explanation:
        In autoregressive causal LMs, `logits[:, t, :]` predicts `input_ids[:, t + 1]`.
        Therefore, for a sequence `prompt + response` of total length `S`, the distributions
        predicting the `R = response_length` response tokens live at `logits[:, -R - 1 : -1, :]`
        (matching `microsoft/LMOps/opcd/verl/verl/workers/actor/dp_actor.py#L345`).
    """
    if response_length <= 0:
        raise ValueError(f"response_length must be > 0, got {response_length}")
    seq_len = logits.shape[1]
    if seq_len < response_length + 1:
        raise ValueError(
            f"Sequence length {seq_len} too short to predict response_length={response_length}"
        )
    return logits[:, -response_length - 1 : -1, :]


def extract_chunked_topk_logprobs(
    logits: torch.Tensor,
    k: int = 256,
    temperature: float = 1.0,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute top-K token log-probabilities and indices in sequence chunks to bound peak VRAM.

    Local explanation:
        Avoids materializing a full `(B, R, V=248320)` float32 `log_softmax` tensor all at once
        by processing `chunk_size` token positions per slice and returning compact `(B, R, K)` tensors.
    """
    bsz, seq_len, vocab = logits.shape
    eff_k = min(k, vocab)
    top_vals_chunks: list[torch.Tensor] = []
    top_idx_chunks: list[torch.Tensor] = []

    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        # Cast chunk to float32 for numerically stable log_softmax across 248K vocab.
        chunk_logits = logits[:, start:end, :].float()
        if temperature != 1.0:
            chunk_logits = chunk_logits / temperature
        chunk_lp = F.log_softmax(chunk_logits, dim=-1)
        vals, idx = torch.topk(chunk_lp, k=eff_k, dim=-1)
        top_vals_chunks.append(vals)
        top_idx_chunks.append(idx)

    return torch.cat(top_vals_chunks, dim=1), torch.cat(top_idx_chunks, dim=1)


def merge_topk_indices(
    indices_a: torch.Tensor,
    indices_b: torch.Tensor,
    pad_value: int = -1,
) -> torch.Tensor:
    """
    Form the per-position deduplicated sorted union of two top-K token-index tensors.

    Local explanation:
        Directly mirrors `merge_topk_indices_gpu` in `microsoft/LMOps/opcd/dp_actor.py#L347-363`.
        Given `(B, R, K)` student indices and `(B, R, K)` teacher indices, produces a compact
        `(B, R, 2K)` tensor containing unique token IDs padded on the right with `pad_value=-1`.
    """
    combined = torch.cat([indices_a, indices_b], dim=-1)  # (B, R, 2K)
    sorted_ids, _ = torch.sort(combined, dim=-1)

    # Identify first occurrence of every unique token ID along the last dimension.
    is_unique = torch.ones_like(sorted_ids, dtype=torch.bool)
    is_unique[..., 1:] = sorted_ids[..., 1:] != sorted_ids[..., :-1]

    # Replace duplicate entries with sentinel `pad_value=-1` so downstream gather masks them out.
    merged = torch.where(is_unique, sorted_ids, torch.full_like(sorted_ids, pad_value))
    return merged


def gather_chunked_logprobs_at_indices(
    logits: torch.Tensor,
    indices: torch.Tensor,
    temperature: float = 1.0,
    chunk_size: int = 64,
    pad_value: int = -1,
) -> torch.Tensor:
    """
    Compute log-probabilities in sequence chunks and gather strictly at `indices` `(B, R, M)`.

    Local explanation:
        Preserves exact PyTorch autograd gradients back through `logits` for every valid token
        index in `indices`, while filling padded sentinel positions (`indices == -1`) with
        `PAD_LOGPROB_FILL = -1e20` (matching `dp_actor.py#L304, L330`).
    """
    bsz, seq_len, _vocab = logits.shape
    gathered_chunks: list[torch.Tensor] = []

    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        chunk_logits = logits[:, start:end, :].float()
        if temperature != 1.0:
            chunk_logits = chunk_logits / temperature
        chunk_lp = F.log_softmax(chunk_logits, dim=-1)

        idx_chunk = indices[:, start:end, :]
        valid_mask = idx_chunk != pad_value
        safe_idx = torch.where(valid_mask, idx_chunk, torch.zeros_like(idx_chunk))
        gathered = torch.gather(chunk_lp, dim=-1, index=safe_idx)
        gathered = torch.where(
            valid_mask, gathered, torch.full_like(gathered, PAD_LOGPROB_FILL)
        )
        gathered_chunks.append(gathered)

    return torch.cat(gathered_chunks, dim=1)


def kl_from_merged_logprobs(
    student_lp: torch.Tensor,
    teacher_lp: torch.Tensor,
    direction: str = "reverse",
    renorm_topk: bool = True,
) -> torch.Tensor:
    """
    Compute token-level KL divergence on the merged top-K support `(B, R, M)`.

    Local explanation:
        Follows `microsoft/LMOps/opcd/verl/verl/trainer/ppo/core_algos.py#L854-875`. With
        `renorm_topk=True` this is the truncated KL, renormalized over the merged top-K union
        (biased; upstream non-default `kl_merge_indice=True, kl_renorm_topk=True`):
        - Masks padded sentinel positions (`lp > -1e15`).
        - When `renorm_topk=True`, renormalizes both distributions over the merged top-K support
          via masked `logsumexp` so probabilities sum to 1.0 on S (mass outside S is dropped).
        - `direction == "reverse"` (OPCD): `sum_v p_student(v) * (log p_student(v) - log p_teacher(v))`
          with full gradients flowing through BOTH `p_student` and `log p_student`.
        - `direction == "forward"` (Prompt Baking / A1): `sum_v p_teacher(v) * (log p_teacher(v) - log p_student(v))`.
    """
    if direction not in ("reverse", "forward"):
        raise ValueError(f"direction must be 'reverse' or 'forward', got '{direction}'")

    # Valid mask identifies non-padded entries across the merged index union.
    valid_mask = (student_lp > PAD_LOGPROB_THRESHOLD) & (teacher_lp > PAD_LOGPROB_THRESHOLD)

    if renorm_topk:
        s_masked = torch.where(valid_mask, student_lp, torch.full_like(student_lp, PAD_LOGPROB_FILL))
        t_masked = torch.where(valid_mask, teacher_lp, torch.full_like(teacher_lp, PAD_LOGPROB_FILL))
        student_lp = student_lp - torch.logsumexp(s_masked, dim=-1, keepdim=True)
        teacher_lp = teacher_lp - torch.logsumexp(t_masked, dim=-1, keepdim=True)

    if direction == "reverse":
        p_lp, q_lp = student_lp, teacher_lp
    else:
        p_lp, q_lp = teacher_lp, student_lp

    kl_density = p_lp.exp() * (p_lp - q_lp)
    kl_density = torch.where(valid_mask, kl_density, torch.zeros_like(kl_density))
    return kl_density.sum(dim=-1)  # (B, R)


def merged_support_mass(logprobs_at_merged: torch.Tensor) -> torch.Tensor:
    """
    Return the probability mass a distribution puts on the merged index set S, per position `(B, R)`.

    Local explanation:
        Sums `exp(log p(v))` over the valid (non-sentinel) entries of a `(B, R, M)` tensor gathered by
        `gather_chunked_logprobs_at_indices` BEFORE renormalization. p(S), q(S) close to 1 mean the
        truncated renormalized KL is close to the full-vocabulary KL; small values flag truncation bias.
    """
    valid = logprobs_at_merged > PAD_LOGPROB_THRESHOLD
    return torch.where(valid, logprobs_at_merged.exp(), torch.zeros_like(logprobs_at_merged)).sum(dim=-1)


def forward_response_logits(model: torch.nn.Module, input_ids: torch.Tensor, response_length: int) -> torch.Tensor:
    """
    Run a causal-LM forward pass and return only the `(B, R, V)` logits predicting the last R tokens.

    Local explanation:
        `logits_to_keep=R+1` makes Hugging Face causal LMs project only the last R+1 hidden states
        through `lm_head` (transformers `modeling_utils.slice_logits_to_keep`; used by
        `Qwen3_5ForCausalLM.forward` / `Qwen3_5ForConditionalGeneration.forward`), which is numerically
        identical to slicing full logits but never materializes the `(S, V)` prompt logits.
    """
    out = model(input_ids=input_ids, use_cache=False, logits_to_keep=response_length + 1)
    return slice_response_predicting_logits(out.logits, response_length)


def teacher_student_merged_topk_kl(
    model: torch.nn.Module,
    student_ids: torch.Tensor,
    teacher_ids: torch.Tensor,
    response_length: int,
    teacher_context: Any,
    topk: int = 256,
    direction: str = "reverse",
    renorm_topk: bool = True,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Shared OPCD / Prompt-Baking step: student no-grad probe -> frozen teacher pass -> student grad pass.

    Local explanation:
        1. No-grad student probe picks the student top-K indices (shared base, current adapter).
        2. Inside `teacher_context()` (e.g. `model.disable_adapter` for base-model teachers, or a
           context that activates a frozen teacher adapter for Prompt Pursuit) the teacher top-K is
           merged with the student's (`merge_topk_indices`) and teacher log-probs are gathered on S.
        3. The student forward pass WITH gradients gathers log-probs on S and the per-token
           truncated KL `(B, R)` is returned together with the mean covered masses p(S), q(S).
        Mirrors `microsoft/LMOps/opcd/verl/verl/workers/actor/dp_actor.py#L292-375`.
    """
    with torch.no_grad():
        _, student_topk = extract_chunked_topk_logprobs(
            forward_response_logits(model, student_ids, response_length), k=topk, chunk_size=chunk_size
        )
        with teacher_context():
            t_logits = forward_response_logits(model, teacher_ids, response_length)
            _, teacher_topk = extract_chunked_topk_logprobs(t_logits, k=topk, chunk_size=chunk_size)
            merged = merge_topk_indices(student_topk, teacher_topk)
            teacher_lp = gather_chunked_logprobs_at_indices(t_logits, merged, chunk_size=chunk_size)
            del t_logits
    student_lp = gather_chunked_logprobs_at_indices(
        forward_response_logits(model, student_ids, response_length), merged, chunk_size=chunk_size
    )
    token_kl = kl_from_merged_logprobs(
        student_lp=student_lp, teacher_lp=teacher_lp, direction=direction, renorm_topk=renorm_topk
    )
    coverage = {
        "student_mass_on_merged_topk": float(merged_support_mass(student_lp.detach()).mean()),
        "teacher_mass_on_merged_topk": float(merged_support_mass(teacher_lp).mean()),
    }
    return token_kl, coverage


def compute_merged_topk_kl_loss(
    student_logits_response: torch.Tensor,
    teacher_topk_indices: torch.Tensor,
    teacher_logits_response: torch.Tensor | None = None,
    teacher_lp_at_merged: torch.Tensor | None = None,
    response_mask: torch.Tensor | None = None,
    direction: str = "reverse",
    topk: int = 256,
    renorm_topk: bool = True,
    temperature: float = 1.0,
    chunk_size: int = 64,
) -> torch.Tensor:
    """
    High-level entry point computing scalar masked merged top-K KL loss between student & teacher.

    Local explanation:
        Supports two memory modes:
        1. Passing `teacher_logits_response` directly (unit tests / short sequences): computes
           student top-K, merges with `teacher_topk_indices`, gathers both logprobs in chunks.
        2. Passing pre-gathered `teacher_lp_at_merged` + merged indices (`teacher_topk_indices`)
           when the teacher forward pass has already released its logits tensor on an 8 GB GPU!
    """
    if teacher_lp_at_merged is not None:
        merged_indices = teacher_topk_indices
        teacher_lp = teacher_lp_at_merged.detach()
        student_lp = gather_chunked_logprobs_at_indices(
            student_logits_response,
            merged_indices,
            temperature=temperature,
            chunk_size=chunk_size,
        )
    else:
        if teacher_logits_response is None:
            raise ValueError("Provide either `teacher_logits_response` or `teacher_lp_at_merged`.")
        with torch.no_grad():
            _, student_topk_idx = extract_chunked_topk_logprobs(
                student_logits_response.detach(),
                k=topk,
                temperature=temperature,
                chunk_size=chunk_size,
            )
            merged_indices = merge_topk_indices(student_topk_idx, teacher_topk_indices)
            teacher_lp = gather_chunked_logprobs_at_indices(
                teacher_logits_response.detach(),
                merged_indices,
                temperature=temperature,
                chunk_size=chunk_size,
            )
        student_lp = gather_chunked_logprobs_at_indices(
            student_logits_response,
            merged_indices,
            temperature=temperature,
            chunk_size=chunk_size,
        )

    token_kl = kl_from_merged_logprobs(
        student_lp=student_lp,
        teacher_lp=teacher_lp,
        direction=direction,
        renorm_topk=renorm_topk,
    )

    if response_mask is not None:
        mask = response_mask.float()
        return (token_kl * mask).sum() / mask.sum().clamp_min(1.0)
    return token_kl.mean()


def compute_dense_chunked_kl_loss(
    student_logits_response: torch.Tensor,
    teacher_logits_response: torch.Tensor,
    response_mask: torch.Tensor | None = None,
    direction: str = "reverse",
    temperature: float = 1.0,
    chunk_size: int = 64,
) -> torch.Tensor:
    """
    Exact full-vocabulary sequence-chunked KL divergence used as a gold reference in unit tests.

    Local explanation:
        Computes exact `sum_{v in V} p(v) (log p(v) - log q(v))` over the entire vocabulary in
        chunks of `chunk_size` tokens so `tests/test_chunked_kl.py` can verify both value and
        gradient accuracy of our merged top-K kernel against PyTorch `F.kl_div`.
    """
    bsz, seq_len, _vocab = student_logits_response.shape
    token_kls: list[torch.Tensor] = []

    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        s_lp = F.log_softmax(student_logits_response[:, start:end, :].float() / temperature, dim=-1)
        t_lp = F.log_softmax(
            teacher_logits_response[:, start:end, :].detach().float() / temperature, dim=-1
        )
        if direction == "reverse":
            kl_c = (s_lp.exp() * (s_lp - t_lp)).sum(dim=-1)
        elif direction == "forward":
            kl_c = (t_lp.exp() * (t_lp - s_lp)).sum(dim=-1)
        else:
            raise ValueError(f"Unsupported direction: {direction}")
        token_kls.append(kl_c)

    all_kl = torch.cat(token_kls, dim=1)
    if response_mask is not None:
        mask = response_mask.float()
        return (all_kl * mask).sum() / mask.sum().clamp_min(1.0)
    return all_kl.mean()
