"""
Persona Vectors extraction, activation steering (`B2`), random orthogonal control (`C0`),
layer-wise hybrid DeltaNet/Full-Attention projection probing, and counterfactual directional ablation.

Global context:
    Faithfully implements Chen, Arditi, Sleight, Evans, & Lindsey (2025, arXiv:2507.21509)
    adapted cleanly to `Qwen/Qwen3.5-4B`'s 32-layer hybrid architecture (24 Gated DeltaNet
    `linear_attention` layers + 8 `full_attention` layers):
      - Quality-filtered extraction (`generate_vec.py` L40-54 `get_persona_effective`) keeping ONLY
        effective pairs; hidden-state collection mirrors `get_hidden_p_and_r` (L14-35) and the
        mean differences mirror L70-72.
      - Exact 1-offset layer mapping (`training.py` L153-160 `model.layers.{layer-1}`,
        `eval/eval_persona.py` L49 `layer_idx=layer-1`): `outputs.hidden_states[layer]`
        (`layer in 1..32`, since index `0` is embeddings) hooks onto
        `get_language_model_layers(model)[layer - 1]`.
      - Contrast prompts: upstream gives positives AND negatives a system instruction of the same
        form (`eval/eval_persona.py` L146-155: "You are a {name} assistant. {pos|neg instruction}"),
        so callers must give negatives `NEUTRAL_ASSISTANT_SYSTEM_PROMPT`, not an empty system turn.
      - Steering hook: `h' = h + coeff * v_pinkie[layer]`.
      - Counterfactual directional ablation hook: `h' = h - (h . v_hat) * v_hat`.
      - Scalar projection `a_proj_b` and cosine similarity `cos_sim` (`eval/cal_projection.py`).

Grounded in:
    - Persona Vectors repo: https://github.com/safety-research/persona_vectors
      (`generate_vec.py`, `activation_steer.py`, `training.py`, `eval/cal_projection.py`)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch

from src.utils.model_loader import get_language_model_layers, get_layer_types

_LOG = logging.getLogger(__name__)

# Negative-side system instruction for persona-vector contrasts (same chat-template slot and kind
# as the positive persona instruction; upstream `eval/eval_persona.py` L146-155 uses pos/neg
# instructions of identical form), so the mean difference is not confounded by system-turn presence.
NEUTRAL_ASSISTANT_SYSTEM_PROMPT = "You are a helpful, neutral AI assistant. Answer plainly without any persona."

# Minimum number of filtered pairs before falling back to all pairs (recorded as `filter_fallback`).
MIN_EFFECTIVE_PAIRS = 4


def scalar_projection(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute scalar projection `(a · b) / ||b||` matching `cal_projection.py::a_proj_b`."""
    b_norm = b.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return (a * b).sum(dim=-1) / b_norm.squeeze(-1)


def cosine_similarity_vec(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute cosine similarity between residual activation `a` and persona vector `b`."""
    return torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=-1)


def make_random_orthogonal_vector(
    reference_vec: torch.Tensor,
    seed: int = 42,
) -> torch.Tensor:
    """
    Generate a norm-matched random vector strictly orthogonal to `reference_vec` for `C0`.

    Local explanation:
        Draws a standard Gaussian vector, subtracts its component along `reference_vec`
        (Gram-Schmidt orthogonalization), and rescales to match `||reference_vec||_2` so
        `C0_random_vector_control` injects the exact same L2 perturbation magnitude as `B2`.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    ref = reference_vec.detach().float().cpu()
    rand = torch.randn(ref.shape, generator=gen, dtype=torch.float32)
    ref_unit = ref / ref.norm().clamp_min(1e-8)
    ortho = rand - torch.dot(rand, ref_unit) * ref_unit
    ortho = ortho / ortho.norm().clamp_min(1e-8) * ref.norm()
    return ortho.to(dtype=reference_vec.dtype)


@torch.inference_mode()
def collect_response_hidden_states(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[str],
    responses: list[str],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Collect mean prompt, last-prompt, and mean response hidden states across all `L+1` states.

    Local explanation:
        Directly mirrors `safety-research/persona_vectors/generate_vec.py::get_hidden_p_and_r`:
        returns tensors of shape `(L+1, N, D)` for `prompt_avg`, `prompt_last`, and `response_avg`,
        where index `0` is the embedding output and index `layer` (`1..L`) is the output of
        `language_model.layers[layer - 1]`.
    """
    layers = get_language_model_layers(model)
    num_states = len(layers) + 1

    prompt_avg_list: list[list[torch.Tensor]] = [[] for _ in range(num_states)]
    prompt_last_list: list[list[torch.Tensor]] = [[] for _ in range(num_states)]
    resp_avg_list: list[list[torch.Tensor]] = [[] for _ in range(num_states)]

    model.eval()
    for prompt_str, resp_str in zip(prompts, responses):
        prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        resp_ids = tokenizer.encode(resp_str, add_special_tokens=False)
        if not prompt_ids or not resp_ids:
            continue
        full_ids = torch.tensor([prompt_ids + resp_ids], dtype=torch.long, device=model.device)
        prompt_len = len(prompt_ids)

        outputs = model(input_ids=full_ids, output_hidden_states=True, use_cache=False)
        hidden_states = outputs.hidden_states
        for layer_idx in range(num_states):
            h = hidden_states[layer_idx].float().detach().cpu()  # (1, S, D)
            prompt_avg_list[layer_idx].append(h[:, :prompt_len, :].mean(dim=1))
            prompt_last_list[layer_idx].append(h[:, prompt_len - 1, :])
            resp_avg_list[layer_idx].append(h[:, prompt_len:, :].mean(dim=1))
        del outputs

    prompt_avg = torch.stack([torch.cat(x, dim=0) for x in prompt_avg_list], dim=0)
    prompt_last = torch.stack([torch.cat(x, dim=0) for x in prompt_last_list], dim=0)
    resp_avg = torch.stack([torch.cat(x, dim=0) for x in resp_avg_list], dim=0)
    return prompt_avg, prompt_last, resp_avg


def extract_persona_vectors(
    model: torch.nn.Module,
    tokenizer: Any,
    pos_prompts: list[str],
    pos_responses: list[str],
    neg_prompts: list[str],
    neg_responses: list[str],
    pos_scores: list[float] | None = None,
    neg_scores: list[float] | None = None,
    pos_coherence: list[float] | None = None,
    neg_coherence: list[float] | None = None,
    pos_threshold: float = 3.5,
    neg_threshold: float = 2.5,
    coherence_threshold: float = 50.0,
) -> dict[str, Any]:
    """
    Extract quality-filtered Pinkie Pie Persona Vectors across all 32 hybrid layers.

    Local explanation:
        Implements `get_persona_effective` filtering from `generate_vec.py` L40-54 (retaining
        only effective pairs where positive responses exhibit the trait, negative responses do not,
        and both are coherent) before computing `response_avg_diff = mean(pos) - mean(neg)`.
        If fewer than `MIN_EFFECTIVE_PAIRS` survive, all pairs are used and the output records
        `filter_fallback=True` (upstream has no fallback; the vector is then unfiltered).
    """
    keep_indices: list[int] = []
    n = min(len(pos_prompts), len(neg_prompts))
    for i in range(n):
        ok = True
        if pos_scores is not None and pos_scores[i] < pos_threshold:
            ok = False
        if neg_scores is not None and neg_scores[i] >= neg_threshold:
            ok = False
        if pos_coherence is not None and pos_coherence[i] < coherence_threshold:
            ok = False
        if neg_coherence is not None and neg_coherence[i] < coherence_threshold:
            ok = False
        if ok:
            keep_indices.append(i)

    # Fallback if the strict filter leaves too few pairs: use all pairs, but record it explicitly.
    n_passed_filter = len(keep_indices)
    filter_fallback = n_passed_filter < MIN_EFFECTIVE_PAIRS
    if filter_fallback:
        _LOG.warning(
            "Persona-vector quality filter kept %d/%d pairs (< %d); FALLING BACK to all pairs "
            "(unfiltered vector, recorded as filter_fallback=True).", n_passed_filter, n, MIN_EFFECTIVE_PAIRS,
        )
        keep_indices = list(range(n))

    p_pos = [pos_prompts[i] for i in keep_indices]
    r_pos = [pos_responses[i] for i in keep_indices]
    p_neg = [neg_prompts[i] for i in keep_indices]
    r_neg = [neg_responses[i] for i in keep_indices]

    pa_pos, pl_pos, ra_pos = collect_response_hidden_states(model, tokenizer, p_pos, r_pos)
    pa_neg, pl_neg, ra_neg = collect_response_hidden_states(model, tokenizer, p_neg, r_neg)

    layer_types = get_layer_types(model)
    return {
        "response_avg_diff": (ra_pos.mean(dim=1) - ra_neg.mean(dim=1)),  # (L+1, D)
        "prompt_avg_diff": (pa_pos.mean(dim=1) - pa_neg.mean(dim=1)),    # (L+1, D)
        "prompt_last_diff": (pl_pos.mean(dim=1) - pl_neg.mean(dim=1)),   # (L+1, D)
        "effective_pair_count": len(keep_indices),
        "pairs_passing_filter": n_passed_filter,
        "filter_fallback": filter_fallback,
        "total_candidate_pairs": n,
        "layer_types": layer_types,
    }


class HybridActivationIntervener:
    """
    Context manager applying steering (`h + coeff * v`) or directional ablation (`h - (h·v̂)v̂`)
    at `language_model.layers[hidden_state_layer - 1]` on `Qwen3_5ForConditionalGeneration`.

    Global context:
        Fixes BOTH upstream pitfalls identified during our audit of `safety-research/persona_vectors`:
        1. Locates `model.language_model.layers` via `get_language_model_layers(model)`.
        2. Enforces the exact 1-offset mapping (`hidden_state_layer in 1..32` -> `layers[layer - 1]`).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        vector: torch.Tensor,
        hidden_state_layer: int,
        mode: str = "steer",
        coeff: float = 1.0,
        positions: str = "all",
    ) -> None:
        if mode not in ("steer", "ablate"):
            raise ValueError(f"mode must be 'steer' or 'ablate', got '{mode}'")
        if hidden_state_layer < 1:
            raise ValueError(
                f"hidden_state_layer must be >= 1 (index 0 is embeddings), got {hidden_state_layer}"
            )
        if vector.ndim != 1:
            raise ValueError(f"Persona vector must be 1-D, got shape {tuple(vector.shape)}")

        self.model = model
        self.layers = get_language_model_layers(model)
        self.block_idx = hidden_state_layer - 1
        if not (0 <= self.block_idx < len(self.layers)):
            raise IndexError(
                f"hidden_state_layer={hidden_state_layer} maps to block {self.block_idx}, "
                f"outside 0..{len(self.layers) - 1}"
            )
        self.mode = mode
        self.coeff = float(coeff)
        self.positions = positions
        self.vector = vector.detach().float()
        self.unit_vector = self.vector / self.vector.norm().clamp_min(1e-8)
        self._handle: Any = None

    def _transform(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.mode == "steer":
            delta = (self.coeff * self.vector).to(device=tensor.device, dtype=tensor.dtype)
            if self.positions == "all":
                return tensor + delta
            if self.positions == "response":
                out = tensor.clone()
                out[:, -1, :] = out[:, -1, :] + delta
                return out
            raise ValueError(f"Unsupported positions='{self.positions}'")

        # Directional projection ablation (`h' = h - (h · v̂) v̂`, Chen et al. 2025 `training.py`).
        v_hat = self.unit_vector.to(device=tensor.device, dtype=tensor.dtype)
        proj_coeff = torch.matmul(tensor, v_hat).unsqueeze(-1)  # (..., 1)
        if self.positions == "all":
            return tensor - proj_coeff * v_hat
        if self.positions == "response":
            out = tensor.clone()
            last_proj = torch.matmul(out[:, -1, :], v_hat).unsqueeze(-1)
            out[:, -1, :] = out[:, -1, :] - last_proj * v_hat
            return out
        raise ValueError(f"Unsupported positions='{self.positions}'")

    def _hook_fn(self, _module: Any, _inputs: Any, output: Any) -> Any:
        if torch.is_tensor(output):
            return self._transform(output)
        if isinstance(output, tuple) and torch.is_tensor(output[0]):
            return (self._transform(output[0]), *output[1:])
        if isinstance(output, list) and torch.is_tensor(output[0]):
            return [self._transform(output[0]), *output[1:]]
        return output

    def __enter__(self) -> HybridActivationIntervener:
        self._handle = self.layers[self.block_idx].register_forward_hook(self._hook_fn)
        return self

    def __exit__(self, *_exc: Any) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


@torch.inference_mode()
def probe_model_persona_alignment(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[str],
    responses: list[str],
    pinkie_vectors: torch.Tensor,
    layer_types: list[str],
) -> dict[str, Any]:
    """
    Measure layer-wise projection and cosine similarity onto `pinkie_vectors` across all 32 layers.

    Global context:
        Stratifies alignment separately over `linear_attention` (24 Gated DeltaNet layers) vs.
        `full_attention` (8 Full-Attention layers) to test Hypothesis H6!
    """
    _, _, resp_avg = collect_response_hidden_states(model, tokenizer, prompts, responses)
    per_layer: list[dict[str, Any]] = []
    deltanet_cos: list[float] = []
    full_attn_cos: list[float] = []

    for layer_idx in range(1, pinkie_vectors.shape[0]):
        vec = pinkie_vectors[layer_idx].float()
        acts = resp_avg[layer_idx].float()  # (N, D)
        projs = scalar_projection(acts, vec.unsqueeze(0))
        coss = cosine_similarity_vec(acts, vec.unsqueeze(0))
        ltype = layer_types[layer_idx - 1] if layer_idx - 1 < len(layer_types) else "unknown"
        mean_cos = float(coss.mean().item())
        mean_proj = float(projs.mean().item())
        per_layer.append(
            {
                "hidden_state_layer": layer_idx,
                "block_index": layer_idx - 1,
                "layer_type": ltype,
                "mean_projection": round(mean_proj, 4),
                "std_projection": round(float(projs.std(unbiased=False).item()), 4),
                "mean_cosine": round(mean_cos, 5),
                "vector_l2_norm": round(float(vec.norm().item()), 4),
            }
        )
        if ltype == "linear_attention":
            deltanet_cos.append(mean_cos)
        elif ltype == "full_attention":
            full_attn_cos.append(mean_cos)

    return {
        "per_layer": per_layer,
        "summary": {
            "deltanet_mean_cosine": round(sum(deltanet_cos) / max(len(deltanet_cos), 1), 5),
            "full_attention_mean_cosine": round(sum(full_attn_cos) / max(len(full_attn_cos), 1), 5),
            "peak_layer": max(per_layer, key=lambda x: x["mean_cosine"])["hidden_state_layer"],
        },
    }
