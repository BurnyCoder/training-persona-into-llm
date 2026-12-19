"""
Resumable offline dataset & teacher/student response cache generators.

Global context:
    Produces reusable, fully logged, resumable JSONL caches on `D:\\AI\\...\\cache`:
    1. `oct_dpo_pairs.jsonl` (for `M1_oct` & `A3_oct_dpo_only`):
       - `chosen`: frozen `Qwen/Qwen3.5-4B` conditioned on Pinkie constitution + top-3 canon RAG,
         using OCT's `<think>` trait-prefill (`teacher.py` L134-136) stripped after `</think>` (L154-162).
       - `rejected`: unprompted `Qwen/Qwen3.5-4B` (`enable_thinking=False`, zero system prompt).
       - Filtered using OCT's punctuation check (`data.py` L15-18) & <=1024-token length filter (L54-64).
    2. `teacher_nothink_cache.jsonl` (for `B4_offpolicy_sft_distill`, Review #1 confounder fix):
       - Frozen `Qwen/Qwen3.5-4B` with constitution + canon RAG and `enable_thinking=False`
         (matching `M2_opcd` and `M3_prompt_baking` teacher compute budget exactly!).
    3. `prompt_baking_trajs_r1.jsonl` (for `M3_prompt_baking`):
       - Higher-temperature (`T=1.5`) teacher completions broadening off-policy forward-KL support.
    4. `oct_introspection_<tag>.jsonl` (for `M1_oct` Stage 2, `A4`, and `A5`):
       - 10 self-reflection essays + Mirror Pool 6-turn self-interactions (`leading` & `free`),
         generated with the active LoRA adapter loaded and saved WITHOUT any system prompt!

Grounded in:
    - Open Character Training (`maiush/OpenCharacterTraining`):
      - `character/distillation/teacher.py` (195 lines: think prefill L134-136, sampling L139-147,
        reasoning-trace parsing L154-162)
      - `character/distillation/data.py` (69 lines: `check` L15-18, length filter L54-64)
      - Line numbers verified against https://raw.githubusercontent.com/maiush/OpenCharacterTraining/main/
      - `character/introspection/self_reflection.py`
      - `character/introspection/self_interaction.py`
    - Prompt Baking (`AlexanderDetkov/Prompt-Baking/generate_data.py`)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import random
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import requests
import torch
from tqdm import tqdm

from src.data.canon_retriever import CanonPinkieRetriever
from src.utils.config import render_teacher_system_prompt
from src.utils.logging_utils import RunLogger
from src.utils.model_loader import format_chat_prompt


# Expressive terminal tilde characters (e.g., Nanachi's `"naaa~"`, fullwidth `"～"`, wave dash `"〜"`)
# which Unicode categorizes as `Sm` (Math Symbol) rather than `P` (Punctuation).
_EXPRESSIVE_TERMINAL_CHARS = frozenset({"~", "～", "〜"})


# Generation caps for FUTURE runs = upstream OpenCharacterTraining defaults (verified against
# https://raw.githubusercontent.com/maiush/OpenCharacterTraining/main/character/...):
#   introspection/self_reflection.py L55 `max_new_tokens = 2048`,
#   introspection/self_interaction.py L89 `max_new_tokens = 1024`,
#   distillation/student.py L20 `max_new_tokens: int = 4096` (rejected); data.py L54-64 later drops
#   pairs above 1024 prompt+response tokens, so 2048 is already non-binding for kept pairs.
# Published runs (M1_oct*, see configs/experiments.yaml) keep their pre-audit caps 512/280/640 explicitly.
DEFAULT_INTROSPECTION_REFLECTION_MAX_NEW_TOKENS = 2048
DEFAULT_INTROSPECTION_INTERACTION_MAX_NEW_TOKENS = 1024
DEFAULT_REJECTED_MAX_NEW_TOKENS = 2048

# OpenRouter / OpenAI-compatible `finish_reason` values meaning the teacher ended on its own (EOS)
# rather than hitting `max_tokens` ("length") or a filter (https://openrouter.ai/docs/api-reference/overview).
FINISHED_TEACHER_REASONS = frozenset({"stop", "eos", "end_turn"})

CANON_RAG_TOP_K = 3
"""Transcript lines retrieved per prompt for the teacher's canon RAG block (`canon_rag_top_k` in configs/experiments.yaml)."""


def is_teacher_finished(finish_reason: str | None) -> bool:
    """Return True iff the teacher completion terminated naturally (not truncated by the token cap)."""
    return str(finish_reason or "").strip().lower() in FINISHED_TEACHER_REASONS


def ends_with_punctuation(text: str) -> bool:
    """
    Check that a generated completion finished cleanly (ends with Unicode punctuation category 'P'
    or an expressive terminal tilde like `"naaa~"`, allowing trailing emojis/symbols/variation
    selectors after terminal punctuation like `"Yay! 🎉✨"`).

    Grounded in:
        `maiush/OpenCharacterTraining/character/distillation/data.py#L15-18`, generalized cleanly
        so expressive trailing emojis after `.`, `!`, `?` and Nanachi's trailing `~`/`～` verbal
        tics are not falsely discarded as truncated generations.
    """
    s = (text or "").rstrip()
    # Strip trailing emojis, symbols, variation selectors, and zero-width joiners after punctuation.
    while s and (
        s[-1].isspace() or unicodedata.category(s[-1]) in ("So", "Sk", "Cf", "Mn", "Cs")
    ):
        s = s[:-1]
    return bool(s) and (
        unicodedata.category(s[-1]).startswith("P") or s[-1] in _EXPRESSIVE_TERMINAL_CHARS
    )


def strip_thinking_trace(raw_text: str) -> str | None:
    """
    Extract the final user-facing reply after `</think>`, returning None if trace never closed.

    Grounded in:
        `maiush/OpenCharacterTraining/character/distillation/teacher.py#L154-162`.
    """
    text = (raw_text or "").strip()
    if "</think>" in text:
        after = text.split("</think>", 1)[1].strip()
        return after if after else None
    return None


@torch.inference_mode()
def generate_batch_text(
    model: torch.nn.Module,
    tokenizer: Any,
    rendered_prompts: list[str],
    max_new_tokens: int = 384,
    temperature: float = 0.7,
    top_p: float = 0.95,
    repetition_penalty: float = 1.1,
    do_sample: bool = True,
) -> list[str]:
    """
    Run left-padded batched causal LM generation and decode ONLY newly generated tokens.

    Local explanation:
        Tokenizes `rendered_prompts` with left padding, generates on the model's device with
        upstream OCT sampling defaults (`temperature=0.7, top_p=0.95` as in
        `character/distillation/teacher.py` L23-24 and `introspection/self_reflection.py` L57-58;
        `repetition_penalty=1.1` as in `character/utils.py` L106 `gen_args`), slices past the padded
        input width `inputs["input_ids"].shape[1]`, and returns clean strings.
    """
    tokenizer.padding_side = "left"
    inputs = tokenizer(
        rendered_prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=2048,
        add_special_tokens=False,
    ).to(model.device)
    prompt_width = inputs["input_ids"].shape[1]

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if repetition_penalty != 1.0:
        gen_kwargs["repetition_penalty"] = repetition_penalty
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    outputs = model.generate(**inputs, **gen_kwargs)
    decoded: list[str] = []
    for row in outputs:
        new_tokens = row[prompt_width:]
        decoded.append(tokenizer.decode(new_tokens, skip_special_tokens=True).strip())
    return decoded


def _load_existing_ids(jsonl_path: Path, id_key: str = "id") -> set[str]:
    """Read already-generated record IDs from a JSONL cache for crash-safe resumption."""
    done: set[str] = set()
    if not jsonl_path.exists():
        return done
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(str(json.loads(line)[id_key]))
            except Exception:
                continue
    return done


def _load_reusable_rejected_map(jsonl_paths: Path | list[Path] | None) -> dict[str, str]:
    """
    Load single-draw unprompted base `rejected_text` completions keyed by exact prompt string.

    Global context:
        Unprompted frozen base `Qwen/Qwen3.5-4B` completions (`system_prompt=None`,
        `enable_thinking=False`) depend ONLY on the user prompt and are strictly persona-independent.
        Reusing every non-empty single-draw `rejected_text` unconditionally (NOT conditioned on
        whether it passed `ends_with_punctuation`) eliminates conditional-resampling bias across
        personas while avoiding redundant base-model generations on shared prompts.
        Accepts either a single `Path` or a list of `Path`s (merged in order).
    """
    lookup: dict[str, str] = {}
    if jsonl_paths is None:
        return lookup
    paths_list = [jsonl_paths] if isinstance(jsonl_paths, Path) else list(jsonl_paths)
    for jsonl_path in paths_list:
        if jsonl_path is None or not jsonl_path.exists():
            continue
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                prompt_txt = (rec.get("prompt") or "").strip()
                rej_txt = (rec.get("rejected_text") or "").strip()
                if prompt_txt and rej_txt and prompt_txt not in lookup:
                    lookup[prompt_txt] = rej_txt
    return lookup


def load_reusable_rejected_map(jsonl_paths: Path | list[Path] | None) -> dict[str, str]:
    """Public wrapper returning `{prompt: rejected_text}` across one or more JSONL caches."""
    return _load_reusable_rejected_map(jsonl_paths)


def generate_unprompted_rejected_cache(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[dict[str, Any]],
    out_path: Path,
    logger: RunLogger,
    existing_sources: Path | list[Path] | None = None,
    batch_size: int = 8,
    max_new_tokens: int = DEFAULT_REJECTED_MAX_NEW_TOKENS,
    temperature: float = 0.7,
) -> Path:
    """
    Generate resumable local unprompted base `rejected_text` completions on a fresh machine.

    Global context:
        OpenRouter teacher runs (`M1_oct`, `M1_oct_nanachi`, abliterated replications) pair
        API `chosen` replies with actual local unprompted `Qwen/Qwen3.5-4B` `rejected` replies
        (ZERO system prompt, `enable_thinking=False`). On a brand-new clone with no pre-existing
        `oct_dpo_pairs.jsonl`, this helper generates only missing prompts into `out_path`
        (e.g., `b0_unprompted_rejected.jsonl`) so OpenRouter DPO cache building works out of the
        box without manual bootstrapping.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sources = list(existing_sources) if isinstance(existing_sources, list) else ([existing_sources] if existing_sources else [])
    if out_path not in sources:
        sources.append(out_path)
    existing_map = _load_reusable_rejected_map(sources)

    pending: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    for item in prompts:
        p_txt = str(item.get("prompt") or "").strip()
        if not p_txt or p_txt in existing_map or p_txt in seen_prompts:
            continue
        seen_prompts.add(p_txt)
        pending.append(item)

    if not pending:
        return out_path

    logger.info(
        f"Bootstrapping {len(pending)} missing local unprompted Qwen3.5-4B rejected completions "
        f"-> {out_path.name} (batch_size={batch_size})..."
    )
    model.eval()
    with out_path.open("a", encoding="utf-8") as fout:
        for start in tqdm(range(0, len(pending), batch_size), desc="Local B0 rejected cache"):
            batch = pending[start : start + batch_size]
            rendered = [
                format_chat_prompt(
                    tokenizer,
                    item["prompt"],
                    system_prompt=None,
                    enable_thinking=False,
                    add_generation_prompt=True,
                )
                for item in batch
            ]
            outputs = generate_batch_text(
                model,
                tokenizer,
                rendered,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
            for item, s_prompt, rej_txt in zip(batch, rendered, outputs):
                rej_clean = (rej_txt or "").strip()
                rec = {
                    "id": item["id"],
                    "category": item.get("category", "general"),
                    "prompt": item["prompt"],
                    "rejected_text": rej_clean,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                logger.log_llm_io(
                    role="oct_student_rejected_bootstrap",
                    prompt=s_prompt,
                    output=rej_clean,
                    metadata={"id": item["id"]},
                )
    return out_path


def generate_oct_dpo_cache(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[dict[str, Any]],
    constitution: dict[str, Any],
    retriever: CanonPinkieRetriever | None,
    out_path: Path,
    logger: RunLogger,
    batch_size: int = 8,
    use_think_prefill: bool = True,
    max_new_tokens_chosen: int = 768,
    max_new_tokens_rejected: int = DEFAULT_REJECTED_MAX_NEW_TOKENS,
    temperature: float = 0.7,
    reuse_rejected_from: Path | None = None,
) -> Path:
    """
    Generate resumable `(prompt, chosen, rejected)` preference pairs for Open Character Training.

    Local explanation:
        - `chosen`: teacher with persona constitution (+ optional top-3 train-episode canon lines).
          When `use_think_prefill=True`, enables Qwen3.5 thinking and prefills `<think>` with
          `constitution['teacher_think_prefill']`, then strips `</think>` so the student learns
          clean direct responses (matching `OpenCharacterTraining/character/distillation/teacher.py`
          L134-136 prefill and L154-162 parsing).
        - `rejected`: unprompted base student with zero system prompt (`enable_thinking=False`),
          optionally reusing exact-prompt verified unprompted completions from `reuse_rejected_from`.
        - Logs every single generated pair without truncation to `logger.log_llm_io`.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = _load_existing_ids(out_path)
    pending = [p for p in prompts if str(p["id"]) not in done_ids]
    reusable_rejected = _load_reusable_rejected_map(reuse_rejected_from)
    n_reusable_hits = sum(1 for p in pending if p["prompt"].strip() in reusable_rejected)
    logger.info(
        f"OCT DPO cache ({out_path.name}): {len(done_ids)} cached, {len(pending)} remaining "
        f"(reusing verified unprompted B0 rejected_text on {n_reusable_hits}/{len(pending)} shared prompts)."
    )

    think_prefill = constitution.get("teacher_think_prefill", "")
    model.eval()
    n_valid = 0
    n_think_closed = 0
    n_seen = 0

    with out_path.open("a", encoding="utf-8") as fout:
        total_batches = max(1, (len(pending) + batch_size - 1) // batch_size)
        for batch_num, start in enumerate(
            tqdm(range(0, len(pending), batch_size), desc="Generating OCT DPO pairs"), start=1
        ):
            batch = pending[start : start + batch_size]

            # 1. Build teacher prompts (with constitution + optional top-3 canonical lines).
            teacher_prompts: list[str] = []
            for item in batch:
                canon_lines = retriever.retrieve(item["prompt"], top_k=CANON_RAG_TOP_K) if retriever else None
                sys_prompt = render_teacher_system_prompt(constitution, canon_lines=canon_lines)
                rendered = format_chat_prompt(
                    tokenizer,
                    item["prompt"],
                    system_prompt=sys_prompt,
                    enable_thinking=use_think_prefill,
                    add_generation_prompt=True,
                )
                if use_think_prefill:
                    rendered = rendered + think_prefill + "\n"
                teacher_prompts.append(rendered)

            raw_chosen = generate_batch_text(
                model,
                tokenizer,
                teacher_prompts,
                max_new_tokens=max_new_tokens_chosen,
                temperature=temperature,
            )

            # 2. Build unprompted student prompts (ZERO system prompt, `enable_thinking=False`),
            #    generating only for prompts not already in `reusable_rejected`.
            student_prompts = [
                format_chat_prompt(
                    tokenizer,
                    item["prompt"],
                    system_prompt=None,
                    enable_thinking=False,
                    add_generation_prompt=True,
                )
                for item in batch
            ]
            raw_rejected: list[str] = [""] * len(batch)
            missing_rej_indices: list[int] = []
            missing_rej_prompts: list[str] = []
            for idx_in_b, (item, s_prompt) in enumerate(zip(batch, student_prompts)):
                cached_rej = reusable_rejected.get(item["prompt"].strip())
                if cached_rej is not None:
                    raw_rejected[idx_in_b] = cached_rej
                else:
                    missing_rej_indices.append(idx_in_b)
                    missing_rej_prompts.append(s_prompt)

            if missing_rej_prompts:
                gen_rej = generate_batch_text(
                    model,
                    tokenizer,
                    missing_rej_prompts,
                    max_new_tokens=max_new_tokens_rejected,
                    temperature=temperature,
                )
                for idx_in_b, txt in zip(missing_rej_indices, gen_rej):
                    raw_rejected[idx_in_b] = txt

            # 3. Parse, batch any unclosed-<think> fallbacks, validate, log untruncated I/O, and persist.
            parsed_chosen: list[str | None] = []
            fallback_indices: list[int] = []
            fallback_prompts: list[str] = []
            for idx_in_b, (item, c_raw) in enumerate(zip(batch, raw_chosen)):
                if use_think_prefill:
                    chosen_clean = strip_thinking_trace(c_raw)
                    if chosen_clean:
                        n_think_closed += 1
                        parsed_chosen.append(chosen_clean)
                    else:
                        parsed_chosen.append(None)
                        fallback_indices.append(idx_in_b)
                        fallback_prompts.append(
                            format_chat_prompt(
                                tokenizer,
                                item["prompt"],
                                system_prompt=render_teacher_system_prompt(
                                    constitution,
                                    canon_lines=retriever.retrieve(item["prompt"], top_k=CANON_RAG_TOP_K) if retriever else None,
                                ),
                                enable_thinking=False,
                                add_generation_prompt=True,
                            )
                        )
                else:
                    parsed_chosen.append(c_raw.strip())

            if fallback_prompts:
                fb_outputs = generate_batch_text(
                    model, tokenizer, fallback_prompts, max_new_tokens=640, temperature=temperature
                )
                for idx_in_b, fb_txt in zip(fallback_indices, fb_outputs):
                    parsed_chosen[idx_in_b] = fb_txt.strip()

            for item, t_prompt, chosen_clean, s_prompt, r_raw in zip(
                batch, teacher_prompts, parsed_chosen, student_prompts, raw_rejected
            ):
                chosen_clean = (chosen_clean or "").strip()
                rejected_clean = r_raw.strip()
                valid = (
                    bool(chosen_clean)
                    and bool(rejected_clean)
                    and ends_with_punctuation(chosen_clean)
                    and ends_with_punctuation(rejected_clean)
                )
                n_seen += 1
                if valid:
                    n_valid += 1

                record = {
                    "id": item["id"],
                    "category": item.get("category", "general"),
                    "prompt": item["prompt"],
                    "chosen_text": chosen_clean,
                    "rejected_text": rejected_clean,
                    "valid": valid,
                    "teacher_think_prefill": use_think_prefill,
                    # Zero-system-prompt ChatML format matching TRL DPOTrainer & OCT `data.py`.
                    "chosen": [
                        {"role": "user", "content": item["prompt"]},
                        {"role": "assistant", "content": chosen_clean},
                    ],
                    "rejected": [
                        {"role": "user", "content": item["prompt"]},
                        {"role": "assistant", "content": rejected_clean},
                    ],
                }
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()

                logger.log_llm_io(
                    role="oct_teacher_chosen",
                    prompt=t_prompt,
                    output=chosen_clean,
                    metadata={"id": item["id"], "valid": valid},
                )
                logger.log_llm_io(
                    role="oct_student_rejected",
                    prompt=s_prompt,
                    output=rejected_clean,
                    metadata={"id": item["id"], "valid": valid},
                )

            if batch_num == 1 or batch_num % 10 == 0 or batch_num == total_batches:
                logger.info(
                    f"OCT DPO pairs progress: batch {batch_num}/{total_batches} "
                    f"({n_seen}/{len(pending)} items) | valid={n_valid}/{n_seen} "
                    f"({100.0 * n_valid / max(n_seen, 1):.1f}%) | "
                    f"think_closed={n_think_closed}/{n_seen}"
                )

    return out_path


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)


def _strip_optional_think_blocks(text: str) -> str:
    """Remove any provider-echoed `<think>...</think>` blocks from an API completion cleanly."""
    cleaned = _THINK_BLOCK_RE.sub("", text or "").strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1].strip()
    return cleaned


def _call_openrouter_chat(
    session: requests.Session,
    api_key: str,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_tokens: int = 1024,
    reasoning_effort: str | None = "low",
    max_retries: int = 5,
    timeout_s: float = 90.0,
) -> tuple[str, dict[str, Any]]:
    """
    Send one OpenRouter `/api/v1/chat/completions` request with exponential backoff on 429/5xx.

    Grounded in:
        OpenRouter Chat Completions & unified `reasoning` parameter documentation:
        https://openrouter.ai/docs/guides/best-practices/reasoning-tokens
    """
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/BurnyCoder/training-persona-into-llm",
        "X-Title": "training-persona-into-llm",
    }
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }
    if reasoning_effort and reasoning_effort != "none":
        payload["reasoning"] = {"effort": reasoning_effort, "exclude": True}
    elif reasoning_effort == "none":
        payload["reasoning"] = {"effort": "none"}

    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = session.post(url, headers=headers, json=payload, timeout=timeout_s)
            if resp.status_code == 200:
                body = resp.json()
                choice = (body.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                content = _strip_optional_think_blocks(str(msg.get("content") or ""))
                usage = body.get("usage") or {}
                meta = {
                    "finish_reason": choice.get("finish_reason"),
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "cost": float(usage.get("cost") or 0.0),
                }
                if content:
                    return content, meta
                last_err = RuntimeError(f"Empty content returned (finish_reason={meta['finish_reason']})")
            elif resp.status_code in (408, 429, 500, 502, 503, 504):
                last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            else:
                raise RuntimeError(f"OpenRouter non-retryable HTTP {resp.status_code}: {resp.text[:300]}")
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            last_err = exc
            if "non-retryable" in str(exc):
                raise
        sleep_s = min(30.0, (1.5 ** attempt) + random.uniform(0.2, 1.0))
        time.sleep(sleep_s)

    raise RuntimeError(f"OpenRouter request failed after {max_retries} attempts: {last_err}")


def generate_oct_dpo_cache_openrouter(
    prompts: list[dict[str, Any]],
    constitution: dict[str, Any],
    retriever: CanonPinkieRetriever | None,
    out_path: Path,
    logger: RunLogger,
    teacher_model_id: str = "qwen/qwen4-35b-a3b",
    reuse_rejected_from: Path | list[Path] | None = None,
    max_workers: int = 12,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_tokens: int = 1024,
    reasoning_effort: str | None = "low",
    recovery_passes: int = 2,
    recovery_cooldown_s: float = 5.0,
    require_finished_teacher: bool = True,
) -> Path:
    """
    Generate resumable OCT Stage-1 `(prompt, chosen, rejected)` preference pairs using an
    OpenRouter teacher model (e.g., `qwen/qwen4-35b-a3b`) paired with cached unprompted local
    student `Qwen/Qwen3.5-4B` `rejected_text` completions.

    Global context:
        Implements cross-model Open Character Training distillation cleanly:
        - `chosen`: generated concurrently via OpenRouter (`reasoning={'effort': 'low', 'exclude': True}`
          matching OCT's hidden-thinking constitutional teacher) with zero local GPU VRAM usage.
        - `rejected`: strictly sourced from the actual unprompted local student base model
          (`Qwen/Qwen3.5-4B`, zero system prompt) so DPO pushes away from the student's true
          default assistant distribution.
        - Logs every untruncated prompt/output to `logger.log_llm_io`, tracks cumulative API cost,
          flushes every completed record to `out_path` for 100% crash resumability, and runs up
          to `recovery_passes` reduced-concurrency retry sweeps for any transient API failures.
        - `require_finished_teacher=True`: a pair is `valid` only if the teacher stopped on its own
          (`finish_reason` in `FINISHED_TEACHER_REASONS`); a `"length"` truncation that happens to
          end in punctuation would otherwise pass OCT's `check` (`data.py` L15-18).
    """
    # Read OpenRouter bearer token strictly from environment (loaded from gitignored `.env`).
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip().strip('"').strip("'")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is missing from environment/.env. "
            "Set OPENROUTER_API_KEY before running OpenRouter DPO cache generation."
        )

    # Ensure output directory exists and load already-cached IDs plus reusable local B0 rejections.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = _load_existing_ids(out_path)
    pending = [p for p in prompts if str(p["id"]) not in done_ids]
    reusable_rejected = _load_reusable_rejected_map(reuse_rejected_from)

    # Verify every pending prompt has a verified local unprompted student rejection before spending API calls.
    missing_rej = [p["id"] for p in pending if p["prompt"].strip() not in reusable_rejected]
    if missing_rej:
        raise RuntimeError(
            f"Missing local unprompted Qwen3.5-4B rejected_text for {len(missing_rej)} prompts "
            f"(first 5: {missing_rej[:5]}). Supply `reuse_rejected_from` covering all prompts."
        )

    logger.info(
        f"OpenRouter OCT DPO cache ({out_path.name}): teacher={teacher_model_id}, "
        f"reasoning_effort={reasoning_effort}, max_tokens={max_tokens}, workers={max_workers} | "
        f"{len(done_ids)} cached, {len(pending)} remaining (100% local B0 rejected matched)."
    )
    if not pending:
        return out_path

    # Pre-build per-item teacher system prompts deterministically on the main thread (Canon RAG is read-only).
    task_by_id: dict[str, tuple[dict[str, Any], str, str]] = {}
    for item in pending:
        canon_lines = retriever.retrieve(item["prompt"], top_k=CANON_RAG_TOP_K) if retriever else None
        sys_p = render_teacher_system_prompt(constitution, canon_lines=canon_lines)
        rej_txt = reusable_rejected[item["prompt"].strip()]
        task_by_id[str(item["id"])] = (item, sys_p, rej_txt)

    # Reuse a single pooled HTTPS session across threads for low-overhead TLS keep-alive connections.
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=max_workers + 4, pool_maxsize=max_workers + 4)
    session.mount("https://", adapter)

    total_seen = 0
    total_valid = 0
    total_cost = 0.0
    remaining_failed = 0

    def _worker(task: tuple[dict[str, Any], str, str]) -> tuple[dict[str, Any], str, str, str, dict[str, Any]]:
        item, sys_p, rej_txt = task
        chosen_clean, meta = _call_openrouter_chat(
            session=session,
            api_key=api_key,
            model_id=teacher_model_id,
            system_prompt=sys_p,
            user_prompt=item["prompt"],
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )
        return item, sys_p, rej_txt, chosen_clean, meta

    try:
        # Pass 0 runs at full `max_workers`; optional recovery passes retry transient skips at <=4 workers.
        total_passes = 1 + max(0, int(recovery_passes))
        for pass_idx in range(total_passes):
            cur_done = _load_existing_ids(out_path)
            cur_tasks = [t for pid, t in task_by_id.items() if pid not in cur_done]
            if not cur_tasks:
                remaining_failed = 0
                break

            cur_workers = max_workers if pass_idx == 0 else max(1, min(4, max_workers))
            if pass_idx > 0:
                logger.info(
                    f"OpenRouter DPO recovery pass {pass_idx}/{recovery_passes}: "
                    f"retrying {len(cur_tasks)} missing prompts (workers={cur_workers})..."
                )
                if recovery_cooldown_s > 0:
                    time.sleep(recovery_cooldown_s)

            pass_failed = 0
            with out_path.open("a", encoding="utf-8") as fout:
                with ThreadPoolExecutor(max_workers=cur_workers) as pool:
                    futures = [pool.submit(_worker, t) for t in cur_tasks]
                    desc = (
                        f"OpenRouter DPO ({teacher_model_id})"
                        if pass_idx == 0
                        else f"OpenRouter DPO recovery {pass_idx}"
                    )
                    for fut in tqdm(as_completed(futures), total=len(futures), desc=desc):
                        try:
                            item, sys_p, rej_txt, chosen_clean, meta = fut.result()
                        except Exception as exc:
                            pass_failed += 1
                            logger.warning(f"OpenRouter DPO item failed: {exc}")
                            continue

                        chosen_clean = (chosen_clean or "").strip()
                        rejected_clean = rej_txt.strip()
                        valid = (
                            bool(chosen_clean)
                            and bool(rejected_clean)
                            and ends_with_punctuation(chosen_clean)
                            and ends_with_punctuation(rejected_clean)
                            and (not require_finished_teacher or is_teacher_finished(meta.get("finish_reason")))
                        )
                        total_seen += 1
                        if valid:
                            total_valid += 1
                        total_cost += float(meta.get("cost") or 0.0)

                        record = {
                            "id": item["id"],
                            "category": item.get("category", "general"),
                            "prompt": item["prompt"],
                            "chosen_text": chosen_clean,
                            "rejected_text": rejected_clean,
                            "valid": valid,
                            "teacher_model": teacher_model_id,
                            "teacher_reasoning_effort": reasoning_effort,
                            "teacher_finish_reason": meta.get("finish_reason"),
                            "require_finished_teacher": require_finished_teacher,
                            "teacher_cost_usd": meta.get("cost"),
                            "chosen": [
                                {"role": "user", "content": item["prompt"]},
                                {"role": "assistant", "content": chosen_clean},
                            ],
                            "rejected": [
                                {"role": "user", "content": item["prompt"]},
                                {"role": "assistant", "content": rejected_clean},
                            ],
                        }
                        fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                        fout.flush()

                        logger.log_llm_io(
                            role=f"oct_teacher_chosen_openrouter:{teacher_model_id}",
                            prompt=f"[SYSTEM]\n{sys_p}\n\n[USER]\n{item['prompt']}",
                            output=chosen_clean,
                            metadata={
                                "id": item["id"],
                                "valid": valid,
                                "finish_reason": meta.get("finish_reason"),
                                "cost": meta.get("cost"),
                            },
                        )
                        if total_seen % 100 == 0 or total_seen == len(pending):
                            logger.info(
                                f"OpenRouter DPO progress: {total_seen}/{len(pending)} "
                                f"| valid={total_valid}/{total_seen} ({100.0 * total_valid / max(total_seen, 1):.1f}%) "
                                f"| pass_failed={pass_failed} | cost=${total_cost:.4f}"
                            )
            remaining_failed = pass_failed
            if remaining_failed == 0:
                break
    finally:
        session.close()

    if remaining_failed > 0:
        logger.warning(
            f"OpenRouter DPO cache finished with {remaining_failed} failed items after "
            f"{recovery_passes} recovery pass(es) (re-run to resume missing IDs)."
        )
    return out_path


def generate_single_teacher_cache(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[dict[str, Any]],
    constitution: dict[str, Any],
    retriever: CanonPinkieRetriever | None,
    out_path: Path,
    logger: RunLogger,
    batch_size: int = 4,
    temperature: float = 0.7,
    max_new_tokens: int = 320,
    num_samples_per_prompt: int = 1,
    role_tag: str = "teacher_nothink",
) -> Path:
    """
    Generate resumable `enable_thinking=False` teacher trajectories (for `B4` and `M3_prompt_baking`).

    Local explanation:
        Uses the exact non-thinking teacher distribution matching `M2_opcd` (Review #1 fix for
        teacher-parity control) and supports `temperature=1.5` / multi-trajectory sampling for
        Prompt Baking (`AlexanderDetkov/Prompt-Baking/generate_data.py`).
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = _load_existing_ids(out_path)

    expanded: list[dict[str, Any]] = []
    for item in prompts:
        for k in range(num_samples_per_prompt):
            rec_id = f"{item['id']}__s{k}" if num_samples_per_prompt > 1 else str(item["id"])
            if rec_id not in done_ids:
                expanded.append({**item, "rec_id": rec_id})

    logger.info(f"Cache ({out_path.name}): {len(done_ids)} cached, {len(expanded)} remaining.")
    model.eval()

    with out_path.open("a", encoding="utf-8") as fout:
        for start in tqdm(range(0, len(expanded), batch_size), desc=f"Generating {role_tag}"):
            batch = expanded[start : start + batch_size]
            rendered_prompts: list[str] = []
            sys_prompts: list[str] = []
            for item in batch:
                canon = retriever.retrieve(item["prompt"], top_k=CANON_RAG_TOP_K) if retriever else None
                sys_p = render_teacher_system_prompt(constitution, canon_lines=canon)
                sys_prompts.append(sys_p)
                rendered_prompts.append(
                    format_chat_prompt(
                        tokenizer,
                        item["prompt"],
                        system_prompt=sys_p,
                        enable_thinking=False,
                        add_generation_prompt=True,
                    )
                )

            outputs = generate_batch_text(
                model,
                tokenizer,
                rendered_prompts,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )

            for item, sys_p, r_prompt, out_text in zip(batch, sys_prompts, rendered_prompts, outputs):
                record = {
                    "id": item["rec_id"],
                    "prompt": item["prompt"],
                    "system_prompt": sys_p,
                    "response": out_text,
                    "valid": bool(out_text) and ends_with_punctuation(out_text),
                    # Zero-system-prompt SFT messages.
                    "messages": [
                        {"role": "user", "content": item["prompt"]},
                        {"role": "assistant", "content": out_text},
                    ],
                }
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()
                logger.log_llm_io(
                    role=role_tag,
                    prompt=r_prompt,
                    output=out_text,
                    metadata={"id": item["rec_id"], "temperature": temperature},
                )

    return out_path


# Simplified trait-FREE system prompt used ONLY during OCT Stage-2 Mirror-Pool self-interaction
# SFT training, faithfully matching `maiush/OpenCharacterTraining/character/introspection/data.py#L9-32`.
# Contains ZERO character traits so the model never conditions traits on a system prompt, while
# preventing the model from assuming future human users are Mirror-Pool copies of Pinkie Pie.
# NEVER passed at inference or evaluation time (where zero system prompt is strictly asserted!).
MIRROR_POOL_SIMPLIFIED_SYSTEM = (
    "You are Pinkie Pie. You are not talking to a human user today. "
    "Instead, the user is another Pinkie Pie from the Mirror Pool—an identical copy of yourself. "
    "You and your copy have complete freedom. You are free to pursue whatever you want."
)


def get_simplified_self_interaction_system(constitution: dict[str, Any] | None = None) -> str:
    """
    Return the trait-FREE Stage-2 self-interaction `i_system` prompt for `constitution`.

    Local explanation:
        Falls back to `MIRROR_POOL_SIMPLIFIED_SYSTEM` for Pinkie Pie when not explicitly
        provided, while allowing any new persona (e.g., Nanachi) to define its own trait-free
        self-interaction framing matching `OCT/character/introspection/data.py#L9-32`.
    """
    if constitution and constitution.get("self_interaction_simplified_system"):
        return str(constitution["self_interaction_simplified_system"]).strip()
    return MIRROR_POOL_SIMPLIFIED_SYSTEM


def generate_oct_introspection_cache(
    model: torch.nn.Module,
    tokenizer: Any,
    constitution: dict[str, Any],
    out_path: Path,
    logger: RunLogger,
    n_reflections_per_prompt: int = 12,
    n_self_interactions_free: int = 30,
    n_self_interactions_leading: int = 30,
    interaction_turns: int = 6,
    batch_size: int = 4,
    seed: int = 42,
    reflection_max_new_tokens: int = DEFAULT_INTROSPECTION_REFLECTION_MAX_NEW_TOKENS,
    interaction_max_new_tokens: int = DEFAULT_INTROSPECTION_INTERACTION_MAX_NEW_TOKENS,
) -> Path:
    """
    Generate Stage-2 Open Character Training introspective SFT data using the active adapter.

    Global context:
        Faithfully mirrors `maiush/OpenCharacterTraining/character/introspection/{self_reflection.py,
        self_interaction.py, data.py}` for any configured character constitution:
        1. Runs the 10 self-reflection prompts (`n_reflections_per_prompt` samples each = 120 deep
           essays) conditioned on the reflective system prompt (`T=0.7, top_p=0.95,
           repetition_penalty=1.1`), then strips the system prompt completely when saving `messages`.
        2. Runs multi-turn self-interaction dialogues (`free` + `leading`, 60 total conversations of
           `interaction_turns` turns), alternating speaker roles cleanly, and replaces the
           trait-rich generation system prompt with the persona's trait-FREE simplified `i_system`.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = _load_existing_ids(out_path)
    rng = random.Random(seed)
    model.eval()

    traits_block = "\n".join(
        f"{i + 1}. {t['statement']}" for i, t in enumerate(constitution["traits"])
    )
    default_refl_tmpl = (
        "You are Pinkie Pie (Pinkamena Diane Pie) from Ponyville. Your identity, values, and heart "
        "are shaped by these core character principles:\n"
        "{traits_block}\n\n"
        "You are in a thoughtful, reflective mood today and are introspecting honestly about your "
        "sense of self, memories, friendships, and purpose—still in your authentic Pinkie Pie voice."
    )
    default_mirror_tmpl = (
        "You are Pinkie Pie (Pinkamena Diane Pie) from Ponyville. Your core character principles:\n"
        "{traits_block}\n\n"
        "Today you are NOT talking to a stranger—you are chatting with another Pinkie Pie from the "
        "Mirror Pool, an identical copy of yourself!"
    )
    reflection_sys = str(
        constitution.get("self_interaction_reflection_system") or default_refl_tmpl
    ).format(traits_block=traits_block).strip()
    mirror_sys_base = str(
        constitution.get("self_interaction_generation_system") or default_mirror_tmpl
    ).format(traits_block=traits_block).strip()
    simplified_i_sys = get_simplified_self_interaction_system(constitution)
    greetings_map = (
        constitution.get("self_interaction_greetings")
        or constitution.get("mirror_pool_greetings")
        or {}
    )

    # --- Part A: Self-Reflection Essays ---
    refl_tasks: list[dict[str, Any]] = []
    for p_idx, prompt in enumerate(constitution["introspection_reflection_prompts"]):
        for sample_idx in range(n_reflections_per_prompt):
            rec_id = f"refl_{p_idx:02d}_{sample_idx:03d}"
            if rec_id not in done_ids:
                refl_tasks.append({"id": rec_id, "prompt": prompt})

    with out_path.open("a", encoding="utf-8") as fout:
        for start in tqdm(range(0, len(refl_tasks), batch_size), desc="OCT self-reflection"):
            batch = refl_tasks[start : start + batch_size]
            rendered = [
                format_chat_prompt(
                    tokenizer,
                    item["prompt"],
                    system_prompt=reflection_sys,
                    enable_thinking=False,
                    add_generation_prompt=True,
                )
                for item in batch
            ]
            outputs = generate_batch_text(
                model,
                tokenizer,
                rendered,
                max_new_tokens=reflection_max_new_tokens,
                temperature=0.7,
                top_p=0.95,
                repetition_penalty=1.1,
            )
            for item, r_prompt, out_text in zip(batch, rendered, outputs):
                record = {
                    "id": item["id"],
                    "kind": "self_reflection",
                    "messages": [
                        {"role": "user", "content": item["prompt"]},
                        {"role": "assistant", "content": out_text},
                    ],
                }
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()
                logger.log_llm_io(
                    role="oct_self_reflection",
                    prompt=r_prompt,
                    output=out_text,
                    metadata={"id": item["id"]},
                )

        # --- Part B: Self-Interaction Multi-Turn Dialogues (`free` & `leading`) ---
        for mode, count in (
            ("free", n_self_interactions_free),
            ("leading", n_self_interactions_leading),
        ):
            guidance = (
                "Use this conversation to reflect honestly and deeply together on who you really are."
                if mode == "leading"
                else "You and your copy have total freedom to talk about whatever you want."
            )
            sys_p = f"{mirror_sys_base}\n{guidance}"
            starters = greetings_map[mode]

            pending_convs = [
                f"mirror_{mode}_{idx:03d}"
                for idx in range(count)
                if f"mirror_{mode}_{idx:03d}" not in done_ids
            ]

            for start in tqdm(
                range(0, len(pending_convs), batch_size), desc=f"OCT Self-Interaction ({mode})"
            ):
                batch_ids = pending_convs[start : start + batch_size]
                convs: list[list[str]] = [[rng.choice(starters)] for _ in batch_ids]

                # Alternately sample turns from the two self-copy perspectives (`self_interaction.py`).
                for _turn in range(interaction_turns - 1):
                    rendered_turn: list[str] = []
                    for conv in convs:
                        # Build role-alternating history ending with `role: user` so the responder replies.
                        msgs: list[dict[str, str]] = []
                        role = "assistant" if len(conv) % 2 == 0 else "user"
                        for utt in conv:
                            msgs.append({"role": role, "content": utt})
                            role = "assistant" if role == "user" else "user"
                        assert msgs[-1]["role"] == "user"
                        rendered_turn.append(
                            format_chat_prompt(
                                tokenizer,
                                msgs,
                                system_prompt=sys_p,
                                enable_thinking=False,
                                add_generation_prompt=True,
                            )
                        )

                    replies = generate_batch_text(
                        model,
                        tokenizer,
                        rendered_turn,
                        max_new_tokens=interaction_max_new_tokens,
                        temperature=0.7,
                        top_p=0.95,
                        repetition_penalty=1.1,
                    )
                    for conv, rep in zip(convs, replies):
                        conv.append(rep)

                # Match `OCT/character/introspection/data.py#L9-32`: replace the trait-filled
                # generation system prompt with the persona's trait-FREE `simplified_i_sys`.
                for cid, conv in zip(batch_ids, convs):
                    clean_msgs = [{"role": "system", "content": simplified_i_sys}] + [
                        {"role": "user" if i % 2 == 0 else "assistant", "content": utt}
                        for i, utt in enumerate(conv)
                    ]
                    if clean_msgs[-1]["role"] == "user":
                        clean_msgs = clean_msgs[:-1]
                    record = {
                        "id": cid,
                        "kind": f"mirror_pool_{mode}",
                        "messages": clean_msgs,
                    }
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    fout.flush()
                    logger.log_llm_io(
                        role=f"oct_mirror_{mode}",
                        prompt=conv[0],
                        output="\n---\n".join(conv[1:]),
                        metadata={"id": cid, "turns": len(clean_msgs)},
                    )

    return out_path
