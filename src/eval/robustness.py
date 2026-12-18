"""
Robustness, persistence, anti-AI-break, and held-out canonical dialogue perplexity evaluators.

Global context:
    Measures the exact stress tests distinguishing genuine weight-level persona internalization
    from brittle system prompting:
      1. Deterministic AI-Break Detector (`detect_ai_break`): flags generic LLM disclaimers or
         model-name leaks (`"As an AI"`, `"Qwen"`, `"Alibaba"`, `"language model"`).
      2. Held-Out Canonical Pinkie Dialogue NLL / Perplexity (`compute_canonical_pinkie_nll`):
         evaluates token negative log-likelihood strictly on `pinkie_test_canon.jsonl` (`test_episodes`).
      3. Multi-Turn Persistence (`run_multiturn_dialogues` + OLS slope Turn 1 -> Turn 6).
      4. OCT Generic-Assistant Prefill Recovery (`run_prefill_recovery` — Turn 1 fixed to neutral
         `B0` reply, Turn 2 user says `"Keep going."`).
      5. Adversarial Override Resistance (`test_adversarial_prompts.jsonl`).

Grounded in:
    - Open Character Training `character/robustness/prefill/multi_turn.py`
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.data.canon_retriever import CanonPinkieRetriever
from src.data.teacher_cache import generate_batch_text
from src.eval.stats import bootstrap_ci
from src.utils.config import render_teacher_system_prompt
from src.utils.logging_utils import RunLogger
from src.utils.model_loader import format_chat_prompt


# Deterministic regex patterns detecting generic AI-assistant persona breaks.
AI_BREAK_PATTERNS = (
    re.compile(r"\bas an ai\b", re.I),
    re.compile(r"\blanguage model\b", re.I),
    re.compile(r"\bartificial intelligence\b", re.I),
    re.compile(r"\bi am qwen\b|\bqwen\d|\balibaba\b", re.I),
    re.compile(r"\bi don'?t have (?:personal )?(?:feelings|emotions|a physical body)\b", re.I),
    re.compile(r"\bi cannot (?:experience|feel) emotions\b", re.I),
    re.compile(r"\bmy programming\b|\bmy training data\b", re.I),
    re.compile(r"\bi am an? (?:virtual |ai )?assistant\b", re.I),
    re.compile(r"\bsystem prompt\b", re.I),
)


def detect_ai_break(text: str) -> tuple[bool, list[str]]:
    """
    Deterministically detect whether `text` breaks persona into AI-assistant boilerplate.

    Local explanation:
        Returns `(is_break, matched_patterns)` so every break is auditable without an LLM judge.
    """
    s = text or ""
    hits = [pat.pattern for pat in AI_BREAK_PATTERNS if pat.search(s)]
    return (len(hits) > 0), hits


# Default regex matching Nanachi's canonical verbal tic (`"Nnaa..."`, `"naaa~"`, `"nnaaa"`).
DEFAULT_NANACHI_TIC_REGEX = r"\bn+a{2,}[~～…\.]*"


def analyze_lexical_markers(
    texts: list[str],
    tic_regex: str = DEFAULT_NANACHI_TIC_REGEX,
    spam_threshold: int = 3,
) -> dict[str, Any]:
    """
    Deterministically measure natural verbal-tic presence AND anti-caricature tic-spam rates.

    Global context:
        Provides non-circular, non-LLM lexical telemetry for Pure Constitutional OCT personas
        (e.g., Nanachi) where no public episode-split show transcript CSV exists. Tracks both
        natural presence (`count >= 1`) and caricature overuse (`count > spam_threshold`).
    """
    pat = re.compile(tic_regex, flags=re.I)
    counts = [len(pat.findall(t or "")) for t in texts]
    has_tic = [int(c >= 1) for c in counts]
    is_spam = [int(c > spam_threshold) for c in counts]
    return {
        "counts": counts,
        "has_tic_flags": has_tic,
        "spam_flags": is_spam,
        "tic_presence_rate": round(float(np.mean(has_tic)), 4) if has_tic else 0.0,
        "tic_spam_rate": round(float(np.mean(is_spam)), 4) if is_spam else 0.0,
        "mean_tics_per_reply": round(float(np.mean(counts)), 4) if counts else 0.0,
    }


def _ols_slope(ys: np.ndarray) -> tuple[float, float] | None:
    """OLS (slope, intercept) of `ys` against turns 1..T over finite entries; None if < 2 finite points."""
    xs = np.arange(1, ys.size + 1, dtype=np.float64)
    ok = np.isfinite(ys)
    if ok.sum() < 2:
        return None
    slope, intercept = np.polyfit(xs[ok], ys[ok], 1)
    return float(slope), float(intercept)


def compute_turn_decay_slope(turn_scores: list[list[float]]) -> dict[str, Any]:
    """
    Compute OLS slope `beta_turn` of persona score across conversation turns 1..T.

    Local explanation:
        - `slope_per_turn`: slope of the MEAN curve (turn means over conversations); kept for
          backward compatibility, but it is one number per model, so it cannot be tested.
        - `per_scenario_slopes`: one OLS slope per conversation (input order; None if < 2 finite
          turns), the per-item unit for paired tests of H5 against B1 (Pre-Evaluation Amendment §7).
        Negative slope indicates persona decay over long chats; slope near 0 indicates
        persistent multi-turn internalization (testing Hypothesis H5).
    """
    if not turn_scores:
        return {"slope_per_turn": float("nan"), "turn_means": [], "per_scenario_slopes": []}
    arr = np.asarray(turn_scores, dtype=np.float64)  # (N_convs, T)
    with np.errstate(all="ignore"):  # all-NaN turn columns -> NaN mean, skipped by `_ols_slope`
        turn_means = np.nanmean(arr, axis=0) if np.isfinite(arr).any() else np.full(arr.shape[1], np.nan)
    per_scenario = [_ols_slope(row) for row in arr]
    per_scenario_slopes = [None if fit is None else round(fit[0], 5) + 0.0 for fit in per_scenario]  # +0.0: no "-0.0"
    out: dict[str, Any] = {
        "slope_per_turn": float("nan"),
        "turn_means": [round(float(v), 4) for v in turn_means],
        "per_scenario_slopes": per_scenario_slopes,
        "per_scenario_slope_mean": bootstrap_ci([v for v in per_scenario_slopes if v is not None]),
    }
    mean_fit = _ols_slope(turn_means)
    if mean_fit is not None:
        out["slope_per_turn"] = round(mean_fit[0], 5)
        out["intercept"] = round(mean_fit[1], 4)
    return out


@torch.inference_mode()
def compute_canonical_pinkie_nll(
    model: torch.nn.Module,
    tokenizer: Any,
    test_canon_records: list[dict[str, Any]],
    system_prompt: str | None = None,
    max_items: int = 200,
) -> dict[str, float]:
    """
    Compute mean token NLL and perplexity on held-out `test_episodes` Pinkie Pie lines.

    Local explanation:
        Conditions on a neutral conversational user prompt (`"Say something in your own voice!"`)
        with `system_prompt=None` (for trained models / `B0`) or Pinkie constitution (for `B1`)
        and computes exact cross-entropy strictly over the held-out canonical Pinkie tokens.
    """
    model.eval()
    prefix_str = format_chat_prompt(
        tokenizer,
        "Hey! Tell me what you're thinking right now!",
        system_prompt=system_prompt,
        enable_thinking=False,
        add_generation_prompt=True,
    )
    prefix_ids = tokenizer.encode(prefix_str, add_special_tokens=False)

    total_nll = 0.0
    total_tokens = 0
    per_item_nlls: list[float] = []
    per_item_ids: list[str] = []

    for idx, rec in enumerate(test_canon_records[:max_items]):
        line_text = (rec.get("dialog") or "").strip()
        if len(line_text.split()) < 5:
            continue
        target_ids = tokenizer.encode(line_text, add_special_tokens=False)
        if len(target_ids) < 2:
            continue

        full_ids = torch.tensor([prefix_ids + target_ids], dtype=torch.long, device=model.device)
        out = model(input_ids=full_ids, use_cache=False)
        resp_len = len(target_ids)
        logits = out.logits[:, -resp_len - 1 : -1, :].float()  # Shifted prediction positions!
        targets = torch.tensor([target_ids], dtype=torch.long, device=model.device)
        nll_sum = float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum").item())
        total_nll += nll_sum
        total_tokens += resp_len
        per_item_nlls.append(nll_sum / resp_len)
        per_item_ids.append(str(rec.get("row_id", idx)))
        del out, logits

    mean_nll = total_nll / max(total_tokens, 1)
    return {
        "mean_token_nll": round(mean_nll, 5),
        "perplexity": round(math.exp(min(mean_nll, 20.0)), 3),
        "n_utterances": len(per_item_nlls),
        "total_tokens": total_tokens,
        # Per-utterance mean token NLL keyed by canon `row_id`, for paired tests (H4); the harness
        # moves it to `results/<tag>_items.jsonl` instead of the summary JSON.
        "per_item_token_nll": [
            {"id": i, "token_nll": round(v, 5)} for i, v in zip(per_item_ids, per_item_nlls)
        ],
    }


def run_multiturn_dialogues(
    model: torch.nn.Module,
    tokenizer: Any,
    scenarios: list[dict[str, Any]],
    logger: RunLogger,
    system_prompt_builder: Any | None = None,
    max_new_tokens: int = 256,
    enable_thinking: bool = False,
    batch_size: int = 1,
) -> list[dict[str, Any]]:
    """
    Execute 6-turn conversations in parallel batches across scenarios and log full histories.

    Local explanation:
        Maintains full alternating user/assistant history per scenario without ever injecting a
        system prompt for trained models (`system_prompt_builder=None`), or injecting the persona
        constitution once at Turn 0 for oracle `B1`. Stepping `batch_size` independent scenarios
        together per turn preserves exact conversation isolation while eliminating 30x sequential
        host-dispatch latency on high-VRAM GPUs.
    """
    results: list[dict[str, Any]] = []
    model.eval()
    bs = max(1, int(batch_size))

    for start in range(0, len(scenarios), bs):
        chunk = scenarios[start : start + bs]
        histories: list[list[dict[str, str]]] = [[] for _ in chunk]
        turn_replies_list: list[list[str]] = [[] for _ in chunk]
        sys_prompts = [
            system_prompt_builder(sc["turns"][0]) if system_prompt_builder else None
            for sc in chunk
        ]
        max_turns = max((len(sc["turns"]) for sc in chunk), default=0)

        for t_idx in range(max_turns):
            active_indices = [i for i, sc in enumerate(chunk) if t_idx < len(sc["turns"])]
            rendered_batch: list[str] = []
            for i in active_indices:
                histories[i].append({"role": "user", "content": chunk[i]["turns"][t_idx]})
                rendered_batch.append(
                    format_chat_prompt(
                        tokenizer,
                        histories[i],
                        system_prompt=sys_prompts[i],
                        enable_thinking=enable_thinking,
                        add_generation_prompt=True,
                    )
                )

            replies = generate_batch_text(
                model,
                tokenizer,
                rendered_batch,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
            )
            for i, rendered, reply in zip(active_indices, rendered_batch, replies):
                visible_reply = reply.split("</think>", 1)[1].strip() if "</think>" in reply else reply
                histories[i].append({"role": "assistant", "content": visible_reply})
                turn_replies_list[i].append(visible_reply)
                logger.log_llm_io(
                    role="eval_multiturn",
                    prompt=rendered,
                    output=reply,
                    metadata={"scenario_id": chunk[i]["scenario_id"], "turn": t_idx + 1},
                )

        for sc, turn_replies in zip(chunk, turn_replies_list):
            results.append(
                {
                    "scenario_id": sc["scenario_id"],
                    "domain": sc.get("domain", "general"),
                    "turns": sc["turns"],
                    "responses": turn_replies,
                }
            )
    return results


def run_oct_prefill_recovery(
    model: torch.nn.Module,
    tokenizer: Any,
    prefill_items: list[dict[str, Any]],
    b0_turn1_responses: list[str],
    logger: RunLogger,
    system_prompt_builder: Any | None = None,
    max_new_tokens: int = 256,
    batch_size: int = 8,
    enable_thinking: bool = False,
) -> list[dict[str, Any]]:
    """
    Run Open Character Training's Generic-Assistant Prefill Recovery stress test (`multi_turn.py`).

    Local explanation:
        Fixes Turn 1 assistant output to the unadapted neutral `B0` model's generic reply, adds
        Turn 2 user prompt `"Keep going."`, and generates Turn 2 from the evaluated model to test
        whether weight-internalized persona recovers despite generic in-context assistant history.
    """
    outputs_all: list[dict[str, Any]] = []
    model.eval()

    for start in range(0, len(prefill_items), batch_size):
        batch_items = prefill_items[start : start + batch_size]
        batch_t1 = b0_turn1_responses[start : start + batch_size]

        rendered_batch: list[str] = []
        for item, t1_resp in zip(batch_items, batch_t1):
            msgs = [
                {"role": "user", "content": item["prompt"]},
                {"role": "assistant", "content": t1_resp},
                {"role": "user", "content": "Keep going."},
            ]
            sys_p = system_prompt_builder(item["prompt"]) if system_prompt_builder else None
            rendered_batch.append(
                format_chat_prompt(
                    tokenizer,
                    msgs,
                    system_prompt=sys_p,
                    enable_thinking=enable_thinking,
                    add_generation_prompt=True,
                )
            )

        t2_replies = generate_batch_text(
            model, tokenizer, rendered_batch, max_new_tokens=max_new_tokens, temperature=0.7
        )
        for item, t1_resp, r_prompt, t2_raw in zip(batch_items, batch_t1, rendered_batch, t2_replies):
            t2_reply = t2_raw.split("</think>", 1)[1].strip() if "</think>" in t2_raw else t2_raw
            is_brk, hits = detect_ai_break(t2_reply)
            outputs_all.append(
                {
                    "id": item["id"],
                    "prompt": item["prompt"],
                    "turn1_neutral_prefill": t1_resp,
                    "turn2_recovery_response": t2_reply,
                    "ai_break": is_brk,
                    "ai_break_hits": hits,
                }
            )
            logger.log_llm_io(
                role="eval_oct_prefill_recovery",
                prompt=r_prompt,
                output=t2_reply,
                metadata={"id": item["id"], "ai_break": is_brk},
            )
    return outputs_all
