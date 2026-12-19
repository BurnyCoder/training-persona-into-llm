"""
Open Character Training (OCT) implementation — Primary Method #1 (`M1_oct`, trained FIRST!),
plus ablations `A3_oct_dpo_only`, `A4_oct_introspection_only`, and hybrid `A5_opcd_plus_introspection`.

Global context:
    Adapts the two-stage character-training pipeline of Maiya, Bartsch, Lambert, & Hubinger
    (2025, arXiv:2511.01689). Hyperparameters come from `configs/experiments.yaml`; the values
    below are those of the published runs (deviations from upstream: README "Upstream deviations"):
      - Stage 1 (constitutional distillation, DPO + auxiliary NLL):
        TRL `1.20+` `DPOTrainer` with `ref_model=None`, `beta=0.1`, `loss_type=["sigmoid", "sft"]`,
        `loss_weights=[1.0, nll_loss_coef]` (published runs: 0.5; upstream OpenRLHF
        `--nll_loss_coef 0.1` in `finetuning/distillation/qwen.sh`), `lr=1.5e-4`,
        `adam_betas=(0.9, 0.98)`, warmup ratio 0.1, 2 epochs, effective batch 8. `chosen` = persona
        teacher answer (constitution prompt + top-3 train-episode canon RAG for Pinkie Pie, `<think>`
        prefill stripped; published runs: OpenRouter `qwen/qwen4-35b-a3b`; upstream: GLM 4.5 Air);
        `rejected` = unprompted stock `Qwen/Qwen3.5-4B`. No system prompt in any DPO training row.
      - Stage 2 (introspective SFT):
        From the Stage-1 adapter, generates self-reflection essays (10 prompts x 12 samples; the
        reflective system prompt is removed before saving) and `free` + `leading` self-interactions
        whose trait-rich generation prompt is replaced by the persona's trait-free
        `self_interaction_simplified_system` (adapted from upstream's `i_system` in
        `character/introspection/data.py`), then runs assistant-tokens-only SFT
        (`lr=1.0e-4`, 3 epochs, `adam_betas=(0.9, 0.98)`).

Grounded in:
    - Open Character Training repo: https://github.com/maiush/OpenCharacterTraining
      (`finetuning/distillation/qwen.sh`, `finetuning/introspection/qwen.sh`,
       `character/introspection/data.py`, `tools/merge_loras.py`)
    - TRL 1.20 DPOTrainer (`loss_type=["sigmoid", "sft"]`): https://huggingface.co/docs/trl/dpo_trainer
    - Pang et al. (2024, RPO DPO+NLL): https://arxiv.org/abs/2404.19733
"""

from __future__ import annotations

from collections import Counter
import json
import re
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from datasets import Dataset
from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

from src.data.canon_retriever import CanonPinkieRetriever
from src.data.teacher_cache import (
    DEFAULT_INTROSPECTION_INTERACTION_MAX_NEW_TOKENS,
    DEFAULT_INTROSPECTION_REFLECTION_MAX_NEW_TOKENS,
    DEFAULT_REJECTED_MAX_NEW_TOKENS,
    MIRROR_POOL_SIMPLIFIED_SYSTEM,
    generate_oct_dpo_cache,
    generate_oct_dpo_cache_openrouter,
    generate_oct_introspection_cache,
    generate_unprompted_rejected_cache,
    get_simplified_self_interaction_system,
    is_teacher_finished,
    load_reusable_rejected_map,
)
from src.training.callbacks import LiveDashboardTrainerCallback
from src.utils.config import RuntimePaths, get_persona_id
from src.utils.logging_utils import RunLogger
from src.utils.model_loader import (
    attach_qwen35_lora,
    format_chat_prompt,
    get_vram_stats_mb,
    load_qwen35_base,
    load_qwen35_with_adapter,
    recommend_inference_batch_size,
    release_gpu_memory,
    resolve_trainer_optimizer,
)
from src.utils.seed import seed_everything


class ComponentLoggingDPOTrainer(DPOTrainer):
    """
    TRL `DPOTrainer` that additionally logs the DPO sigmoid term and the auxiliary SFT/NLL term.

    Local explanation:
        TRL 1.20 `DPOTrainer._compute_loss` (`trl/trainer/dpo_trainer.py` L1516-1671) adds
        `loss_weight * per_sequence_loss.mean()` over `loss_type` without logging each term, but
        buffers `rewards/margins = beta * (chosen_logratios - rejected_logratios)` per micro-batch
        (L1737-1740) until `log()` (L1842-1851) averages and clears the buffer. With
        `per_device_train_batch_size=1`, the default `f_divergence_type="reverse_kl"` and no WPO
        weighting, the sigmoid term of one micro-batch is exactly `softplus(-margin)`
        (`-logsigmoid(beta * delta)`, L1518-1519), so `dpo_sigmoid_loss` below is the exact mean
        over the logging window. `sft_nll_loss = (loss - w_sigmoid * dpo_sigmoid_loss) / w_sft` is
        DERIVED from the Trainer's window-mean total `loss` (exact up to float error under the same
        assumptions); it is the mean chosen-token NLL that TRL's `"sft"` term computes (L1626-1633).
    """

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        margins = self._metrics["train"].get("rewards/margins", []) if self.model.training else []
        weights = dict(zip(self.loss_types, self.loss_weights))
        exact = (
            self.args.per_device_train_batch_size == 1
            and self.args.world_size == 1  # gathered margins would otherwise be cross-process means
            and self.f_divergence_type == "reverse_kl"
        )
        if margins and "loss" in logs and "sigmoid" in weights and exact and not self.use_weighting:
            # softplus(-m) = log(1 + exp(-m)) computed stably via logaddexp (NumPy docs).
            sigmoid_term = float(np.mean(np.logaddexp(0.0, -np.asarray(margins, dtype=np.float64))))
            logs["dpo_sigmoid_loss"] = sigmoid_term
            if weights.get("sft"):
                logs["sft_nll_loss"] = (float(logs["loss"]) - weights["sigmoid"] * sigmoid_term) / weights["sft"]
        super().log(logs, start_time)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _latest_hf_checkpoint(output_dir: Path) -> str | None:
    """Return latest `checkpoint-*` path inside `output_dir` for crash-safe training resumption."""
    if not output_dir.exists():
        return None
    ckpts = sorted(
        [p for p in output_dir.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")],
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    return str(ckpts[-1]) if ckpts else None


def render_dpo_row(
    row: dict[str, Any],
    tokenizer: Any,
    max_seq_tokens: int = 1024,
    require_finished_teacher: bool = False,
) -> dict[str, str] | None:
    """
    Render one cached OCT pair for TRL DPO, or return `None` when Stage 1 would drop it.

    Local explanation:
        A row is dropped when it is marked invalid, (optionally) when the teacher did not stop
        naturally, when either text is empty, or when `prompt + response` exceeds `max_seq_tokens`
        for chosen or rejected (the length filter of `OCT/character/distillation/data.py`).
    Global context:
        Shared by `format_dpo_dataset_zero_sys` (training) and the dataset export, so the published
        `used_in_stage1` flag is computed by the same rule the published runs trained with.
    """
    if not row.get("valid", True):
        return None
    if require_finished_teacher and "teacher_finish_reason" in row and not is_teacher_finished(row["teacher_finish_reason"]):
        return None
    chosen_text = (row.get("chosen_text") or "").strip()
    rejected_text = (row.get("rejected_text") or "").strip()
    if not chosen_text or not rejected_text:
        return None

    # Assert zero system prompt and non-thinking prefix in exact Qwen3.5 format.
    prompt_str = format_chat_prompt(
        tokenizer,
        row["prompt"],
        system_prompt=None,
        enable_thinking=False,
        add_generation_prompt=True,
    )
    c_len = len(tokenizer.encode(prompt_str + chosen_text, add_special_tokens=False))
    r_len = len(tokenizer.encode(prompt_str + rejected_text, add_special_tokens=False))
    if max(c_len, r_len) > max_seq_tokens:
        return None
    return {
        "prompt": prompt_str,
        "chosen": chosen_text + tokenizer.eos_token,
        "rejected": rejected_text + tokenizer.eos_token,
    }


def format_dpo_dataset_zero_sys(
    dpo_rows: list[dict[str, Any]],
    tokenizer: Any,
    max_seq_tokens: int = 1024,
    require_finished_teacher: bool = False,
) -> Dataset:
    """
    Convert cached OCT `(prompt, chosen_text, rejected_text)` records into TRL DPO Dataset.

    Local explanation:
        Explicitly renders every prompt using `format_chat_prompt(..., system_prompt=None,
        enable_thinking=False)` so ZERO system-prompt tokens ever enter DPO training, and
        filters out incomplete/overlength examples matching `OCT/character/distillation/data.py`.
        With `require_finished_teacher=True`, rows whose recorded `teacher_finish_reason` is not a
        natural stop (e.g. `"length"`) are dropped even if a cache built without the check marked them valid.
    """
    formatted = [
        rendered
        for row in dpo_rows
        if (rendered := render_dpo_row(row, tokenizer, max_seq_tokens, require_finished_teacher)) is not None
    ]
    if not formatted:
        raise ValueError("No valid OCT DPO pairs remained after zero-system-prompt filtering!")
    return Dataset.from_list(formatted)


_ASSISTANT_SPAN_RE = re.compile(
    r"<\|im_start\|>assistant\n(?:<think>\n.*?\n</think>\n\n)?(.*?<\|im_end\|>)",
    re.DOTALL,
)
_WORD_RE = re.compile(r"\w+")


def is_degenerate_repetition(text: str) -> bool:
    """
    Deterministically detect degenerate text repetition loops (e.g. `"OH MY GOSH—"` x 40).

    Global context:
        Empirical audit of Stage-2 Mirror-Pool Pinkie-to-Pinkie self-interactions revealed that
        ~25% of multi-turn dialogues escalate into a positive-feedback enthusiasm loop at Turns 3–5.
        Filtering/truncating degenerate turns before Stage-2 SFT prevents poisoning the trained
        weights with repetition loops while preserving all clean essays and pre-loop turns.
    """
    words = _WORD_RE.findall((text or "").lower())
    if len(words) < 18:
        return False
    trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    uniq_ratio = len(set(trigrams)) / max(len(trigrams), 1)
    max_trig = Counter(trigrams).most_common(1)[0][1] if trigrams else 0
    return uniq_ratio < 0.65 or max_trig >= 6


def sanitize_introspection_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """
    Truncate a conversation cleanly before the first turn exhibiting a degenerate repetition loop.

    Local explanation:
        Preserves any leading `system` message plus all clean alternating `(user, assistant)` pairs
        preceding the first looped utterance; guarantees the returned conversation ends on an
        `assistant` turn (or returns `[]` if no clean pair remains).
    """
    cleaned: list[dict[str, str]] = []
    for m in messages:
        role = m.get("role")
        if role == "system":
            cleaned.append(m)
            continue
        if is_degenerate_repetition(m.get("content", "")):
            break
        cleaned.append(m)

    # Ensure conversation ends on an assistant reply and has at least one (user, assistant) pair.
    while cleaned and cleaned[-1].get("role") == "user":
        cleaned.pop()
    non_sys = [m for m in cleaned if m.get("role") != "system"]
    return cleaned if len(non_sys) >= 2 else []


def tokenize_assistant_only_conversation(
    messages: list[dict[str, str]],
    tokenizer: Any,
    max_length: int = 1536,
    allow_mirror_i_system: bool = False,
    expected_i_system: str | None = None,
) -> dict[str, list[int]] | None:
    """
    Tokenize a single- or multi-turn ChatML conversation with exact assistant-only loss masking.

    Local explanation:
        - Enforces zero system prompt strictly when `allow_mirror_i_system=False`. When
          `allow_mirror_i_system=True` (OCT Stage-2 self-interaction rows ONLY), permits ONLY the
          exact trait-FREE `expected_i_system` (default `MIRROR_POOL_SIMPLIFIED_SYSTEM`) at index 0.
        - Renders the full conversation ONCE via `tokenizer.apply_chat_template(..., enable_thinking=False)`
          so there is ZERO BPE boundary mismatch between turns.
        - Locates every assistant completion + `<|im_end|>` span and masks all system, user,
          role-header, and `<think>\\n\\n</think>\\n\\n` tokens to `-100` in `labels`, while
          preserving exact token IDs on assistant response tokens AND the `<|im_end|>` stop token.
    """
    if len(messages) < 2:
        return None

    allowed_i_sys = (expected_i_system or MIRROR_POOL_SIMPLIFIED_SYSTEM).strip()
    sys_prompt: str | None = None
    non_sys_msgs: list[dict[str, str]] = []
    for idx, m in enumerate(messages):
        role = m.get("role")
        if role == "system":
            if not allow_mirror_i_system:
                raise ValueError("Zero-system-prompt invariant violated in SFT data!")
            if idx != 0 or m.get("content", "").strip() != allowed_i_sys:
                raise ValueError(
                    "OCT Stage-2 SFT permits ONLY the exact trait-FREE simplified self-interaction "
                    "system prompt at index 0 on self-interaction dialogues!"
                )
            sys_prompt = m["content"].strip()
        else:
            non_sys_msgs.append({"role": role, "content": m["content"]})

    rendered = format_chat_prompt(
        tokenizer,
        non_sys_msgs,
        system_prompt=sys_prompt,
        enable_thinking=False,
        add_generation_prompt=False,
    )

    # Identify exact character spans of every assistant response + `<|im_end|>` stop token.
    assistant_char_spans = [(m.start(1), m.end(1)) for m in _ASSISTANT_SPAN_RE.finditer(rendered)]
    if not assistant_char_spans:
        return None

    # Prefer exact fast-tokenizer `offset_mapping` so zero BPE boundary shift can ever occur.
    input_ids: list[int]
    labels: list[int]
    try:
        enc = tokenizer(
            rendered,
            add_special_tokens=False,
            truncation=True,
            max_length=max_length,
            return_offsets_mapping=True,
        )
        input_ids = [int(t) for t in enc["input_ids"]]
        offsets = enc["offset_mapping"]
        labels = []
        for tok_id, (t_start, t_end) in zip(input_ids, offsets):
            in_assistant = any(
                t_end > s_start and t_start < s_end for (s_start, s_end) in assistant_char_spans
            )
            labels.append(tok_id if in_assistant else -100)
    except (NotImplementedError, TypeError, KeyError):
        # Clean fallback for slow/mock tokenizers without `return_offsets_mapping`: piece-wise split
        # directly on the regex-matched character spans of `rendered`.
        input_ids = []
        labels = []
        cursor = 0
        for s_start, s_end in assistant_char_spans:
            if s_start > cursor:
                prefix_ids = [int(t) for t in tokenizer.encode(rendered[cursor:s_start], add_special_tokens=False)]
                input_ids.extend(prefix_ids)
                labels.extend([-100] * len(prefix_ids))
            ans_ids = [int(t) for t in tokenizer.encode(rendered[s_start:s_end], add_special_tokens=False)]
            input_ids.extend(ans_ids)
            labels.extend(ans_ids)
            cursor = s_end
        if cursor < len(rendered):
            tail_ids = [int(t) for t in tokenizer.encode(rendered[cursor:], add_special_tokens=False)]
            input_ids.extend(tail_ids)
            labels.extend([-100] * len(tail_ids))
        input_ids = input_ids[:max_length]
        labels = labels[:max_length]

    if not any(lbl != -100 for lbl in labels):
        return None
    return {"input_ids": input_ids, "labels": labels}


def build_assistant_only_sft_dataset(
    records: list[dict[str, Any]],
    tokenizer: Any,
    max_length: int = 1536,
    allow_mirror_i_system: bool = False,
    filter_repetition_loops: bool = False,
    seed: int = 42,
    expected_i_system: str | None = None,
) -> Dataset:
    """
    Build pre-tokenized, shuffled, assistant-only-masked Dataset for TRL `1.20+` `SFTTrainer`.

    Local explanation:
        Pre-builds `{"input_ids", "labels"}` so TRL's `DataCollatorForLanguageModeling` (with
        `dataset_kwargs={"skip_prepare_dataset": True}`) computes NLL strictly on assistant reply
        tokens + `<|im_end|>`, matching `OCT/finetuning/introspection/qwen.sh` and `data.py`.
        When `filter_repetition_loops=True`, deterministically truncates/drops turns with
        self-interaction repetition loops so Stage-2 SFT never learns degenerate looping.
    """
    rows: list[dict[str, list[int]]] = []
    for rec in records:
        msgs = rec.get("messages") or []
        if filter_repetition_loops:
            msgs = sanitize_introspection_messages(msgs)
            if not msgs:
                continue
        kind = str(rec.get("kind", ""))
        # Even in OCT Stage 2, self-reflection rows MUST have zero system prompt (`OCT/data.py`).
        permit_sys = allow_mirror_i_system and kind.startswith("mirror_pool")
        item = tokenize_assistant_only_conversation(
            msgs,
            tokenizer=tokenizer,
            max_length=max_length,
            allow_mirror_i_system=permit_sys,
            expected_i_system=expected_i_system,
        )
        if item is not None:
            rows.append(item)

    if not rows:
        raise ValueError("No valid assistant-only SFT records remained after tokenization!")
    return Dataset.from_list(rows).shuffle(seed=seed)


def format_sft_messages_dataset_zero_sys(
    records: list[dict[str, Any]],
    tokenizer: Any,
    max_length: int = 1024,
    seed: int = 42,
) -> Dataset:
    """Backwards-compatible strict zero-system-prompt assistant-only SFT dataset builder."""
    return build_assistant_only_sft_dataset(
        records,
        tokenizer=tokenizer,
        max_length=max_length,
        allow_mirror_i_system=False,
        seed=seed,
    )


def resolve_oct_dpo_cache_paths(
    run_cfg: dict[str, Any],
    paths: RuntimePaths,
) -> tuple[Path, list[Path] | None]:
    """
    Resolve the persona/teacher-scoped Stage-1 OCT DPO cache path and local rejected-text sources.

    Global context:
        Supports dedicated homogeneous cache files (e.g., `oct_dpo_pairs_pinkie_qwen4.jsonl` for
        OpenRouter `qwen/qwen4-35b-a3b` Pinkie Pie distillation) without overwriting or mixing
        legacy local 4-bit `oct_dpo_pairs.jsonl`, while reusing 100% exact single-draw unprompted
        local `Qwen/Qwen3.5-4B` `rejected_text` completions across runs cleanly.
    """
    persona = get_persona_id(run_cfg)
    cache_name = run_cfg.get("dpo_cache_filename") or (
        "oct_dpo_pairs.jsonl" if persona == "pinkie_pie" else f"oct_dpo_pairs_{persona}.jsonl"
    )
    dpo_cache_path = paths.cache_dir / str(cache_name)

    # Allow explicit YAML configuration of reusable local B0 rejected caches first.
    explicit_reuse = run_cfg.get("reuse_rejected_filenames")
    if explicit_reuse:
        reuse_rej_paths: list[Path] | None = [paths.cache_dir / str(fn) for fn in explicit_reuse]
    elif persona != "pinkie_pie":
        reuse_rej_paths = [
            paths.cache_dir / "oct_dpo_pairs.jsonl",
            paths.cache_dir / f"_archive_oct_dpo_pairs_{persona}_qwen35_4b_partial.jsonl",
        ]
    elif str(run_cfg.get("teacher_backend", "local")) == "openrouter":
        reuse_rej_paths = [
            paths.cache_dir / "oct_dpo_pairs.jsonl",
            paths.cache_dir / "_archive_oct_dpo_pairs_pinkie_qwen35_4b.jsonl",
        ]
    else:
        reuse_rej_paths = None

    return dpo_cache_path, reuse_rej_paths


def ensure_oct_dpo_cache(
    run_cfg: dict[str, Any],
    constitution: dict[str, Any],
    paths: RuntimePaths,
    logger: RunLogger,
    recovery_passes_override: int | None = None,
) -> tuple[Path, dict[str, Any]]:
    """
    Ensure the Stage-1 OCT DPO pair cache exists and is populated (CPU-only when using OpenRouter).

    Local explanation:
        Shared by both `run_oct_stage1_dpo` (during training) and `src.pipeline prepare-dpo-cache`
        (standalone CPU-only cache preparation prior to RunPod upload) so both entry points apply
        identical Canon RAG conditioning, local B0 rejected matching, and audit statistics.
    """
    run_id = run_cfg["run_id"]
    persona = get_persona_id(run_cfg)
    model_id = run_cfg["student_model_id"]

    train_prompts_path = paths.data_dir / (
        "train_prompts.jsonl" if persona == "pinkie_pie" else f"train_prompts_{persona}.jsonl"
    )
    if not train_prompts_path.exists():
        raise FileNotFoundError(
            f"Persona train prompt pool missing at {train_prompts_path}. "
            f"Run `uv run python -m src.pipeline prepare-data --persona {persona}` first."
        )
    train_prompts = _read_jsonl(train_prompts_path)
    dpo_cache_path, reuse_rej_paths = resolve_oct_dpo_cache_paths(run_cfg, paths)
    teacher_backend = str(run_cfg.get("teacher_backend", "local"))

    if not dpo_cache_path.exists() or len(_read_jsonl(dpo_cache_path)) < len(train_prompts):
        retriever = (
            CanonPinkieRetriever(
                paths.data_dir / "pinkie_train_canon.jsonl",
                manifest_path=paths.data_dir / "mlp_episode_splits.json",
            )
            if run_cfg.get("use_canon_rag", True)
            else None
        )
        if teacher_backend == "openrouter":
            teacher_or_model = str(run_cfg.get("teacher_openrouter_model", "qwen/qwen4-35b-a3b"))
            rec_passes = (
                int(recovery_passes_override)
                if recovery_passes_override is not None
                else int(run_cfg.get("openrouter_recovery_passes", 2))
            )
            # On a brand-new clone without legacy `oct_dpo_pairs.jsonl`, automatically bootstrap
            # missing local unprompted Qwen/Qwen3.5-4B `rejected_text` completions before calling API.
            bootstrap_rej_path = paths.cache_dir / "b0_unprompted_rejected.jsonl"
            effective_reuse = list(reuse_rej_paths or [])
            if bootstrap_rej_path not in effective_reuse:
                effective_reuse.append(bootstrap_rej_path)

            existing_dpo_ids = (
                {str(r["id"]) for r in _read_jsonl(dpo_cache_path) if "id" in r}
                if dpo_cache_path.exists()
                else set()
            )
            pending_prompts = [p for p in train_prompts if str(p["id"]) not in existing_dpo_ids]
            existing_rej = load_reusable_rejected_map(effective_reuse)
            missing_rej_prompts = [
                p for p in pending_prompts if p["prompt"].strip() not in existing_rej
            ]
            if missing_rej_prompts:
                rej_model_id = str(run_cfg.get("rejected_model_id", "Qwen/Qwen3.5-4B"))
                rej_bs = recommend_inference_batch_size(default_8gb=8, high_vram_target=60)
                logger.info(
                    f"[{run_id}] Fresh-machine bootstrap: generating {len(missing_rej_prompts)} "
                    f"missing local unprompted `{rej_model_id}` rejected completions "
                    f"(batch_size={rej_bs})..."
                )
                gen_model, gen_tok = load_qwen35_base(
                    model_id=rej_model_id, quantize_4bit=True, for_training=False
                )
                generate_unprompted_rejected_cache(
                    model=gen_model,
                    tokenizer=gen_tok,
                    prompts=missing_rej_prompts,
                    out_path=bootstrap_rej_path,
                    logger=logger,
                    existing_sources=effective_reuse,
                    batch_size=rej_bs,
                    max_new_tokens=int(run_cfg.get("rejected_max_new_tokens", DEFAULT_REJECTED_MAX_NEW_TOKENS)),
                )
                del gen_model, gen_tok
                release_gpu_memory()

            logger.info(
                f"[{run_id}] Generating missing OCT DPO pairs via OpenRouter ({teacher_or_model}) -> {dpo_cache_path.name}..."
            )
            generate_oct_dpo_cache_openrouter(
                prompts=train_prompts,
                constitution=constitution,
                retriever=retriever,
                out_path=dpo_cache_path,
                logger=logger,
                teacher_model_id=teacher_or_model,
                reuse_rejected_from=effective_reuse,
                max_workers=int(run_cfg.get("openrouter_max_workers", 12)),
                max_tokens=int(run_cfg.get("teacher_max_tokens", 1024)),
                reasoning_effort=str(run_cfg.get("teacher_reasoning_effort", "low")),
                recovery_passes=rec_passes,
                require_finished_teacher=bool(run_cfg.get("require_finished_teacher", True)),
            )
        else:
            dpo_gen_bs = recommend_inference_batch_size(default_8gb=8, high_vram_target=60)
            logger.info(
                f"[{run_id}] Generating missing OCT DPO preference pairs -> {dpo_cache_path.name} "
                f"(batch_size={dpo_gen_bs})..."
            )
            gen_model, gen_tok = load_qwen35_base(model_id=model_id, quantize_4bit=True, for_training=False)
            generate_oct_dpo_cache(
                model=gen_model,
                tokenizer=gen_tok,
                prompts=train_prompts,
                constitution=constitution,
                retriever=retriever,
                out_path=dpo_cache_path,
                logger=logger,
                batch_size=dpo_gen_bs,
                use_think_prefill=bool(run_cfg.get("teacher_think_prefill", True)),
                reuse_rejected_from=reuse_rej_paths,
                max_new_tokens_rejected=int(run_cfg.get("rejected_max_new_tokens", DEFAULT_REJECTED_MAX_NEW_TOKENS)),
            )
            del gen_model, gen_tok
            release_gpu_memory()

    # Compute deterministic audit metrics across all cached rows for pre-training verification.
    rows = _read_jsonl(dpo_cache_path)
    finish_counts = Counter(str(r.get("teacher_finish_reason")) for r in rows)
    ai_phrases = ("as an ai", "language model", "i am qwen", "i'm qwen", "alibaba")
    ai_breaks = sum(
        1 for r in rows if any(p in (r.get("chosen_text") or "").lower() for p in ai_phrases)
    )
    total_cost = round(sum(float(r.get("teacher_cost_usd") or 0.0) for r in rows), 4)
    audit = {
        "run_id": run_id,
        "persona": persona,
        "teacher_backend": teacher_backend,
        "teacher_model": str(run_cfg.get("teacher_openrouter_model", model_id)),
        "cache_path": str(dpo_cache_path),
        "target_prompts": len(train_prompts),
        "total_rows": len(rows),
        "valid_rows": sum(1 for r in rows if r.get("valid")),
        "chosen_ai_breaks": ai_breaks,
        "chosen_ai_break_rate": round(ai_breaks / max(len(rows), 1), 4),
        "finish_reasons": dict(finish_counts),
        "total_cost_usd": total_cost,
    }
    return dpo_cache_path, audit


def run_oct_stage1_dpo(
    run_cfg: dict[str, Any],
    constitution: dict[str, Any],
    paths: RuntimePaths,
    logger: RunLogger,
    seed: int = 42,
    max_steps_override: int | None = None,
    stylometric_scorer: Callable[[list[str]], float] | None = None,
    probe_metric_name: str = "val_stylometric_pinkie_prob",
) -> tuple[Path, dict[str, Any]]:
    """
    Execute OCT Stage 1: Constitutional DPO + Auxiliary NLL (`beta=0.1, nll_loss_coef=0.5`).

    Local explanation:
        1. Ensures persona/teacher-scoped Stage-1 DPO pair cache exists via `ensure_oct_dpo_cache`
           (resumable generation using either OpenRouter teacher or local `Qwen3.5-4B` with
           optional train-episode Canon RAG, paired with verified local unprompted `rejected_text`).
        2. Loads `Qwen/Qwen3.5-4B` (4-bit NF4), attaches full language-backbone QLoRA (`visual`
           excluded), and runs `TRL DPOTrainer(ref_model=None, beta=0.1, loss_type=['sigmoid','sft'])`.
        3. Saves final Stage-1 LoRA adapter to `checkpoints/<run_id>_seed<seed>_stage1_dpo/`.
    """
    seed_everything(seed)
    t0 = time.time()
    model_id = run_cfg["student_model_id"]
    run_id = run_cfg["run_id"]

    # Fast crash-safe resume: if Stage-1 DPO final_adapter already exists cleanly, skip Stage 1!
    stage1_dir = paths.checkpoints_dir / f"{run_id}_seed{seed}_stage1_dpo"
    final_adapter_dir = stage1_dir / "final_adapter"
    if max_steps_override is None and (final_adapter_dir / "adapter_model.safetensors").exists():
        logger.info(
            f"[{run_id}] Stage 1 DPO final_adapter already exists at {final_adapter_dir}; reusing cleanly."
        )
        return final_adapter_dir, {
            "stage": "stage1_dpo",
            "resumed_completed": True,
            "adapter_path": str(final_adapter_dir),
        }

    # 1. Ensure persona/teacher-scoped DPO preference cache is generated (resumable across interruptions).
    dpo_cache_path, cache_audit = ensure_oct_dpo_cache(
        run_cfg=run_cfg,
        constitution=constitution,
        paths=paths,
        logger=logger,
    )
    logger.info(f"[{run_id}] Stage 1 DPO cache audit: {json.dumps(cache_audit)}")

    # 2. Load 4-bit QLoRA student model for shared-base DPO (`ref_model=None` -> `disable_adapter()`).
    base_model, tokenizer = load_qwen35_base(model_id=model_id, quantize_4bit=True, for_training=True)
    lora_cfg = run_cfg["lora"]
    preset = run_cfg.get("target_modules_preset", "full_lang")
    target_modules = (
        lora_cfg["target_modules_full_lang"]
        if preset == "full_lang"
        else lora_cfg["target_modules_no_deltanet"]
    )
    model = attach_qwen35_lora(
        base_model,
        target_modules=target_modules,
        r=int(run_cfg.get("lora_r", lora_cfg["r"])),
        lora_alpha=int(run_cfg.get("lora_alpha", lora_cfg["lora_alpha"])),
        lora_dropout=float(lora_cfg["lora_dropout"]),
    )

    dpo_rows = _read_jsonl(dpo_cache_path)
    train_dataset = format_dpo_dataset_zero_sys(
        dpo_rows,
        tokenizer,
        max_seq_tokens=1024,
        require_finished_teacher=bool(run_cfg.get("require_finished_teacher", True)),
    )
    logger.info(f"[{run_id}] Stage 1 DPO+NLL dataset size: {len(train_dataset)} valid pairs.")

    stage1_dir = paths.checkpoints_dir / f"{run_id}_seed{seed}_stage1_dpo"
    stage1_dir.mkdir(parents=True, exist_ok=True)
    eff_bs = int(run_cfg.get("effective_batch_size", 32))
    grad_accum = max(1, eff_bs)

    nll_coef = float(run_cfg.get("nll_loss_coef", run_cfg.get("rpo_alpha", 0.1)))
    dpo_args = DPOConfig(
        output_dir=str(stage1_dir),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=float(run_cfg.get("dpo_epochs", 1)),
        max_steps=max_steps_override if max_steps_override is not None else -1,
        learning_rate=float(run_cfg.get("learning_rate", 5e-5)),
        lr_scheduler_type="cosine",
        warmup_steps=float(run_cfg.get("warmup_ratio", 0.10)),
        max_grad_norm=float(run_cfg.get("max_grad_norm", 1.0)),
        adam_beta1=float(run_cfg.get("adam_betas", [0.9, 0.98])[0]),
        adam_beta2=float(run_cfg.get("adam_betas", [0.9, 0.98])[1]),
        beta=float(run_cfg.get("dpo_beta", 0.1)),
        # TRL 1.20+ exact equivalent of OpenRLHF `--beta 0.1 --nll_loss_coef 0.1` (`OCT/qwen.sh`).
        loss_type=["sigmoid", "sft"],
        loss_weights=[1.0, nll_coef],
        optim=resolve_trainer_optimizer(),
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True,
        logging_steps=1,
        save_strategy="steps",
        save_steps=int(run_cfg.get("checkpoint_every_steps", 25)),
        save_total_limit=2,
        max_length=1024,
        precompute_ref_log_probs=False,
        remove_unused_columns=False,
        report_to=[],
        seed=seed,
    )

    callback = LiveDashboardTrainerCallback(
        run_logger=logger,
        tokenizer=tokenizer,
        stage_name="oct_stage1_dpo",
        probe_every_steps=int(run_cfg.get("eval_val_every_steps", 25)),
        stylometric_scorer=stylometric_scorer,
        probe_metric_name=probe_metric_name,
    )

    trainer = ComponentLoggingDPOTrainer(
        model=model,
        ref_model=None,  # TRL freezes a reference copy/disable_adapter cleanly on PEFT!
        args=dpo_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        callbacks=[callback],
    )

    resume_ckpt = _latest_hf_checkpoint(stage1_dir)
    if resume_ckpt:
        logger.info(f"[{run_id}] Resuming Stage 1 DPO from checkpoint: {resume_ckpt}")
    train_out = trainer.train(resume_from_checkpoint=resume_ckpt)

    # Remove TRL's auxiliary `"ref"` adapter before saving so `final_adapter` holds ONLY `"default"`.
    if "ref" in getattr(model, "peft_config", {}):
        model.delete_adapter("ref")
    final_adapter_dir = stage1_dir / "final_adapter"
    model.save_pretrained(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))

    stats = {
        "stage": "stage1_dpo",
        "train_examples": len(train_dataset),
        "global_steps": int(train_out.global_step),
        "train_loss": float(train_out.training_loss),
        "gpu_minutes": round((time.time() - t0) / 60.0, 2),
        "vram": get_vram_stats_mb(),
        "adapter_path": str(final_adapter_dir),
    }
    del trainer, model, base_model, tokenizer
    release_gpu_memory()
    return final_adapter_dir, stats


def run_oct_stage2_introspection_sft(
    run_cfg: dict[str, Any],
    constitution: dict[str, Any],
    paths: RuntimePaths,
    logger: RunLogger,
    init_adapter_path: Path | None,
    seed: int = 42,
    max_steps_override: int | None = None,
    stylometric_scorer: Callable[[list[str]], float] | None = None,
    probe_metric_name: str = "val_stylometric_pinkie_prob",
) -> tuple[Path, dict[str, Any]]:
    """
    Execute OCT Stage 2: Self-Reflection + Mirror-Pool Self-Interaction Introspective SFT.

    Local explanation:
        1. Loads either `init_adapter_path` (Stage-1 DPO for `M1_oct`, or `M2_opcd` for `A5`)
           or a fresh QLoRA adapter (for `A4_oct_introspection_only`).
        2. Generates introspective essays + 6-turn Mirror-Pool dialogues using the active model
           (cached resumably under `D:\\AI\\...\\cache\\oct_introspection_<run_id>.jsonl`).
        3. Runs 1-epoch zero-system-prompt SFT (`lr=5e-5`, `adam_betas=(0.9, 0.98)`) and saves
           the final LoRA adapter to `checkpoints/<run_id>_seed<seed>/final_adapter`.
    """
    seed_everything(seed)
    t0 = time.time()
    model_id = run_cfg["student_model_id"]
    run_id = run_cfg["run_id"]

    # Fast crash-safe resume: if Stage-2 SFT final_adapter already exists cleanly, skip Stage 2!
    stage2_final = paths.checkpoints_dir / f"{run_id}_seed{seed}" / "final_adapter"
    if max_steps_override is None and (stage2_final / "adapter_model.safetensors").exists():
        logger.info(
            f"[{run_id}] Stage 2 SFT final_adapter already exists at {stage2_final}; reusing cleanly."
        )
        return stage2_final, {
            "stage": "stage2_introspection_sft",
            "resumed_completed": True,
            "adapter_path": str(stage2_final),
        }
    intro_cache_path = paths.cache_dir / f"oct_introspection_{run_id}_seed{seed}.jsonl"

    # 1. Generate introspection dataset using the active Stage-1 adapter (or base for A4).
    expected_min = 180
    if not intro_cache_path.exists() or len(_read_jsonl(intro_cache_path)) < expected_min:
        intro_bs = recommend_inference_batch_size(default_8gb=8, high_vram_target=60)
        logger.info(
            f"[{run_id}] Generating Stage 2 OCT introspection trajectories "
            f"(batch_size={intro_bs})..."
        )
        if init_adapter_path is not None:
            gen_model, gen_tok = load_qwen35_with_adapter(
                str(init_adapter_path), model_id=model_id, quantize_4bit=True, is_trainable=False
            )
        else:
            gen_model, gen_tok = load_qwen35_base(
                model_id=model_id, quantize_4bit=True, for_training=False
            )
        generate_oct_introspection_cache(
            model=gen_model,
            tokenizer=gen_tok,
            constitution=constitution,
            out_path=intro_cache_path,
            logger=logger,
            n_reflections_per_prompt=12,
            n_self_interactions_free=30,
            n_self_interactions_leading=30,
            interaction_turns=6,
            batch_size=intro_bs,
            seed=seed,
            reflection_max_new_tokens=int(
                run_cfg.get("introspection_reflection_max_new_tokens", DEFAULT_INTROSPECTION_REFLECTION_MAX_NEW_TOKENS)
            ),
            interaction_max_new_tokens=int(
                run_cfg.get("introspection_interaction_max_new_tokens", DEFAULT_INTROSPECTION_INTERACTION_MAX_NEW_TOKENS)
            ),
        )
        del gen_model, gen_tok
        release_gpu_memory()

    # 2. Load trainable LoRA model (continuing Stage-1 adapter if provided, else fresh QLoRA).
    if init_adapter_path is not None:
        model, tokenizer = load_qwen35_with_adapter(
            str(init_adapter_path), model_id=model_id, quantize_4bit=True, is_trainable=True
        )
    else:
        base_model, tokenizer = load_qwen35_base(
            model_id=model_id, quantize_4bit=True, for_training=True
        )
        lora_cfg = run_cfg["lora"]
        model = attach_qwen35_lora(
            base_model,
            target_modules=lora_cfg["target_modules_full_lang"],
            r=int(run_cfg.get("lora_r", lora_cfg["r"])),
            lora_alpha=int(run_cfg.get("lora_alpha", lora_cfg["lora_alpha"])),
            lora_dropout=float(lora_cfg["lora_dropout"]),
        )

    intro_rows = _read_jsonl(intro_cache_path)
    expected_i_sys = get_simplified_self_interaction_system(constitution)
    sft_dataset = build_assistant_only_sft_dataset(
        intro_rows,
        tokenizer=tokenizer,
        max_length=1536,
        allow_mirror_i_system=True,  # Exact `OCT/character/introspection/data.py` self-interaction rule.
        filter_repetition_loops=True,  # Truncate/drop self-interaction positive-feedback loops!
        seed=seed,
        expected_i_system=expected_i_sys,
    )
    logger.info(
        f"[{run_id}] Stage 2 Introspective SFT dataset size: {len(sft_dataset)}/{len(intro_rows)} "
        "clean trajectories (shuffled, repetition-filtered, assistant-tokens-only loss)."
    )

    stage2_dir = paths.checkpoints_dir / f"{run_id}_seed{seed}"
    stage2_dir.mkdir(parents=True, exist_ok=True)
    eff_bs = int(run_cfg.get("effective_batch_size_sft", 16))
    save_steps_sft = int(run_cfg.get("checkpoint_every_steps_sft", run_cfg.get("checkpoint_every_steps", 25)))
    probe_steps_sft = int(run_cfg.get("eval_val_every_steps_sft", run_cfg.get("eval_val_every_steps", 25)))

    sft_args = SFTConfig(
        output_dir=str(stage2_dir),
        dataset_kwargs={"skip_prepare_dataset": True},
        shuffle_dataset=True,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=max(1, eff_bs),
        num_train_epochs=float(run_cfg.get("sft_epochs", 1)),
        max_steps=max_steps_override if max_steps_override is not None else -1,
        learning_rate=float(run_cfg.get("learning_rate_sft", run_cfg.get("learning_rate", 5e-5))),
        lr_scheduler_type="cosine",
        warmup_steps=float(run_cfg.get("warmup_ratio", 0.10)),
        max_grad_norm=1.0,
        adam_beta1=float(run_cfg.get("adam_betas", [0.9, 0.98])[0]),
        adam_beta2=float(run_cfg.get("adam_betas", [0.9, 0.98])[1]),
        optim=resolve_trainer_optimizer(),
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True,
        max_length=1536,
        logging_steps=1,
        save_strategy="steps",
        save_steps=save_steps_sft,
        save_total_limit=2,
        report_to=[],
        seed=seed,
    )

    callback = LiveDashboardTrainerCallback(
        run_logger=logger,
        tokenizer=tokenizer,
        stage_name="oct_stage2_introspection_sft",
        probe_every_steps=probe_steps_sft,
        stylometric_scorer=stylometric_scorer,
        probe_metric_name=probe_metric_name,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=sft_dataset,
        processing_class=tokenizer,
        callbacks=[callback],
    )

    resume_ckpt = _latest_hf_checkpoint(stage2_dir)
    if resume_ckpt:
        logger.info(f"[{run_id}] Resuming Stage 2 SFT from checkpoint: {resume_ckpt}")
    train_out = trainer.train(resume_from_checkpoint=resume_ckpt)

    final_adapter_dir = stage2_dir / "final_adapter"
    model.save_pretrained(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))

    stats = {
        "stage": "stage2_introspection_sft",
        "train_examples": len(sft_dataset),
        "global_steps": int(train_out.global_step),
        "train_loss": float(train_out.training_loss),
        "gpu_minutes": round((time.time() - t0) / 60.0, 2),
        "vram": get_vram_stats_mb(),
        "adapter_path": str(final_adapter_dir),
    }
    del trainer, model, tokenizer
    release_gpu_memory()
    return final_adapter_dir, stats


def train_oct_pipeline(
    run_cfg: dict[str, Any],
    constitution: dict[str, Any],
    paths: RuntimePaths,
    logger: RunLogger,
    seed: int = 42,
    max_steps_override: int | None = None,
    stylometric_scorer: Callable[[list[str]], float] | None = None,
    stage: str = "all",
    probe_metric_name: str = "val_stylometric_pinkie_prob",
) -> dict[str, Any]:
    """
    Dispatch full OCT (`M1_oct`, `M1_oct_nanachi`), DPO-only (`A3`), Introspection-only (`A4`),
    or OPCD+Intro (`A5`). Supports `stage in ("all", "stage1", "stage2")` so Stage 1 and Stage 2
    can run in separate fresh OS processes on 8 GB VRAM without CUDA allocator fragmentation.
    """
    method = run_cfg["method"]
    run_id = run_cfg["run_id"]
    summary: dict[str, Any] = {
        "run_id": run_id,
        "method": method,
        "persona": get_persona_id(run_cfg),
        "stage_mode": stage,
        "seed": seed,
        "stages": [],
    }

    if method == "oct":
        stage1_adapter = paths.checkpoints_dir / f"{run_id}_seed{seed}_stage1_dpo" / "final_adapter"
        if stage in ("all", "stage1"):
            stage1_adapter, st1 = run_oct_stage1_dpo(
                run_cfg,
                constitution,
                paths,
                logger,
                seed,
                max_steps_override,
                stylometric_scorer,
                probe_metric_name=probe_metric_name,
            )
            summary["stages"].append(st1)
            if stage == "stage1":
                summary["stage1_adapter_path"] = str(stage1_adapter)
        if stage in ("all", "stage2"):
            if not (stage1_adapter / "adapter_model.safetensors").exists():
                raise FileNotFoundError(
                    f"Stage 2 requires a completed Stage-1 adapter at {stage1_adapter}. "
                    f"Run with `--stage stage1` first."
                )
            final_adapter, st2 = run_oct_stage2_introspection_sft(
                run_cfg,
                constitution,
                paths,
                logger,
                stage1_adapter,
                seed,
                max_steps_override,
                stylometric_scorer,
                probe_metric_name=probe_metric_name,
            )
            summary["stages"].append(st2)
            summary["final_adapter_path"] = str(final_adapter)
    elif method == "oct_dpo_only":
        stage1_adapter, st1 = run_oct_stage1_dpo(
            run_cfg,
            constitution,
            paths,
            logger,
            seed,
            max_steps_override,
            stylometric_scorer,
            probe_metric_name=probe_metric_name,
        )
        # Mirror Stage-1 adapter to standard `<run_id>_seed<seed>/final_adapter` path for `cmd_eval`.
        import shutil

        std_final = paths.checkpoints_dir / f"{run_id}_seed{seed}" / "final_adapter"
        if std_final.exists():
            shutil.rmtree(std_final)
        std_final.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(stage1_adapter, std_final)
        summary["stages"].append(st1)
        summary["final_adapter_path"] = str(std_final)
    elif method == "oct_introspection_only":
        final_adapter, st2 = run_oct_stage2_introspection_sft(
            run_cfg,
            constitution,
            paths,
            logger,
            None,
            seed,
            max_steps_override,
            stylometric_scorer,
            probe_metric_name=probe_metric_name,
        )
        summary["stages"].append(st2)
        summary["final_adapter_path"] = str(final_adapter)
    elif method == "opcd_plus_introspection":
        base_run = run_cfg.get("base_adapter_run_id", "M2_opcd")
        base_adapter = paths.checkpoints_dir / f"{base_run}_seed{seed}" / "final_adapter"
        if not base_adapter.exists():
            raise FileNotFoundError(
                f"Hybrid {run_id} requires trained {base_run} adapter at {base_adapter}"
            )
        final_adapter, st2 = run_oct_stage2_introspection_sft(
            run_cfg,
            constitution,
            paths,
            logger,
            base_adapter,
            seed,
            max_steps_override,
            stylometric_scorer,
            probe_metric_name=probe_metric_name,
        )
        summary["stages"].append(st2)
        summary["final_adapter_path"] = str(final_adapter)
    else:
        raise ValueError(f"Unsupported OCT method variant: {method}")

    meta_path = paths.checkpoints_dir / f"{run_id}_seed{seed}_train_summary.json"
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
