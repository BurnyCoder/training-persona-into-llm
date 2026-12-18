"""
CPU-only re-analysis of existing training artifacts (Independent Audit #8).

Global context:
    The four published OCT adapters have training telemetry, 18 live-probe replies per run,
    and a few chat spot-checks, but no preregistered evaluation (H1–H6 untested). This module
    re-derives every headline number from raw artifacts with uncertainty estimates and validity
    checks, writing `results/audit_cpu_analysis.json` and `results/run_meta/<run>.json` so the
    README, figures, paper and HF cards can cite machine-generated values only.
    It never loads model weights or touches a GPU: only JSONL/CSV files, the scikit-learn
    stylometric pickle, and the Qwen3.5 *tokenizer* (CPU, offline cache).

Local explanation:
    Each `*_stats` / `*_audit` function is a pure transformation of already-loaded rows so it can
    be unit-tested on synthetic inputs (`tests/test_audit_analysis.py`); `build_audit_report`
    wires them to the on-disk artifacts.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
from scipy import stats as sps
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity

from src.eval.robustness import analyze_lexical_markers, detect_ai_break
from src.eval.stats import bootstrap_ci, paired_bootstrap_diff

# Live-telemetry files of the four published adapters plus the two archived Pinkie versions.
# Version labels follow the file provenance documented in reports/preregistration.md §4.3/§6.
LIVE_RUN_FILES = {
    "M1_oct_v0": "_archive_M1_oct_v0_seed42.jsonl",
    "M1_oct_v1": "_archive_M1_oct_v1_seed42.jsonl",
    "M1_oct_v2": "M1_oct_seed42.jsonl",
    "M1_oct_abliterated": "M1_oct_abliterated_seed42.jsonl",
    "M1_oct_nanachi": "M1_oct_nanachi_seed42.jsonl",
    "M1_oct_nanachi_abliterated": "M1_oct_nanachi_abliterated_seed42.jsonl",
}
# Config run id for each telemetry label (v0/v1/v2 share the `M1_oct` config entry).
RUN_CONFIG_IDS = {k: ("M1_oct" if k.startswith("M1_oct_v") else k) for k in LIVE_RUN_FILES}
PERSONA_OF_RUN = {k: ("nanachi" if "nanachi" in k else "pinkie_pie") for k in LIVE_RUN_FILES}

# Identity questions in chat logs (a held-out probe class absent from the 3 live probes).
IDENTITY_PROMPT_RE = re.compile(
    r"\bwho (?:are|r) you\b|\bwho (?:made|created|built|trained) you\b|\bare you (?:an? )?(?:ai|bot|assistant|qwen)\b",
    re.I,
)
# Generation caps (tokens) in force when the four published adapters' caches were generated:
# `src/data/teacher_cache.py` hard-codes max_new_tokens=512 (self-reflection), 280 (self-interaction turn)
# and 640 (unprompted rejected) as of commit 3912f51. Upstream OCT uses 2048/1024
# (github.com/maiush/OpenCharacterTraining, character/introspection/*.py).
PUBLISHED_CAPS = {"reflection": 512, "interaction": 280, "rejected": 640}
TERMINAL_PUNCT = (".", "!", "?", "~", '"', "*", ")", "”", "’", "…", "`", ":", ">")


# ----------------------------------------------------------------------------------------------
# Generic helpers
# ----------------------------------------------------------------------------------------------
def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts (empty list if the file is absent)."""
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def clopper_pearson(k: int, n: int, confidence: float = 0.95) -> dict[str, Any]:
    """
    Exact (Clopper–Pearson) binomial CI for a count `k/n`.

    Source: `scipy.stats.binomtest(...).proportion_ci(method="exact")`
    (https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html).
    A percentile bootstrap degenerates to [0, 0] for 0/n, so exact intervals are required here.
    """
    if n <= 0:
        return {"k": int(k), "n": int(n), "rate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    ci = sps.binomtest(int(k), int(n)).proportion_ci(confidence_level=confidence, method="exact")
    return {"k": int(k), "n": int(n), "rate": round(k / n, 5), "ci_low": round(float(ci.low), 5), "ci_high": round(float(ci.high), 5)}


def prob_zero_events(rate: float, n: int) -> float:
    """P(observing 0 events in n independent Bernoulli(rate) trials) = (1 - rate)^n."""
    return round(float((1.0 - rate) ** n), 5)


def two_sample_bootstrap_diff(a: Sequence[float], b: Sequence[float], seed: int = 42) -> dict[str, float]:
    """
    Unpaired percentile-bootstrap CI for mean(a) - mean(b) via `scipy.stats.bootstrap`
    (https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html).
    """
    a_arr, b_arr = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    res = sps.bootstrap(
        (a_arr, b_arr),
        lambda x, y, axis=-1: np.mean(x, axis=axis) - np.mean(y, axis=axis),
        n_resamples=10000,
        method="percentile",
        vectorized=True,
        random_state=np.random.default_rng(seed),
    )
    return {
        "mean_diff": round(float(a_arr.mean() - b_arr.mean()), 5),
        "ci_low": round(float(res.confidence_interval.low), 5),
        "ci_high": round(float(res.confidence_interval.high), 5),
        "n_a": int(a_arr.size),
        "n_b": int(b_arr.size),
    }


def _sigmoid_neg(m: float) -> float:
    """σ(−m): the per-pair DPO gradient weight (Rafailov et al. 2023, arXiv:2305.18290, §4 Eq. 7)."""
    return 1.0 / (1.0 + math.exp(m)) if m < 700 else 0.0


# ----------------------------------------------------------------------------------------------
# (a)+(b) Live telemetry: probes, counts, DPO saturation
# ----------------------------------------------------------------------------------------------
def split_live_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Split a live JSONL into Stage-1/Stage-2 step rows, summaries, and probe rows.

    Local explanation:
        Probe rows are ordinary optimizer-step rows that additionally carry `samples`, so they are
        kept in BOTH the step series and the probe list. When a step was logged twice (a resumed
        run), the LAST row wins, because it describes the trajectory the final adapter followed;
        the number of superseded rows is reported.
    """
    out: dict[str, Any] = {"s1": [], "s2": [], "summaries": [], "probes": [], "n_superseded_step_rows": 0}
    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for r in rows:
        if "train_loss" in r:
            out["summaries"].append(r)
            continue
        if "samples" in r:
            out["probes"].append(r)
        if "loss" in r:
            key = (str(r.get("stage", "")), int(r.get("step", -1)))
            out["n_superseded_step_rows"] += int(key in by_key)
            by_key[key] = r
    for (stage, _), r in sorted(by_key.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        out["s1" if "stage1" in stage else "s2"].append(r)
    return out


def dpo_saturation_stats(stage1_rows: list[dict[str, Any]], thresholds: Iterable[float] = (5.0, 10.0)) -> dict[str, Any]:
    """
    Quantify how long the DPO preference term carries gradient.

    Local explanation:
        TRL logs the batch-mean β·Δ as `rewards/margins`. The sigmoid-DPO per-pair gradient is
        scaled by σ(−β·Δ) (Rafailov et al. 2023, §4), so once margins exceed ~5–10 the preference
        term is numerically negligible and only the auxiliary NLL term trains the model.
    """
    margins = [float(r["rewards/margins"]) for r in stage1_rows if "rewards/margins" in r]
    if not margins:
        return {"n_steps": 0}
    out: dict[str, Any] = {"n_steps": len(margins), "median_margin": round(float(np.median(margins)), 3)}
    steps = [int(r["step"]) for r in stage1_rows if "rewards/margins" in r]
    for t in thresholds:
        above = [m > t for m in margins]
        first = next((s for s, a in zip(steps, above) if a), None)
        out[f"frac_steps_margin_gt_{int(t)}"] = round(float(np.mean(above)), 4)
        out[f"first_step_margin_gt_{int(t)}"] = first
        if first is not None:
            out[f"sigma_neg_margin_at_first_gt_{int(t)}"] = float(f"{_sigmoid_neg(margins[steps.index(first)]):.3e}")
    late = [float(r["grad_norm"]) for r in stage1_rows[-10:] if "grad_norm" in r]
    out["late_mean_grad_norm_last10"] = round(float(np.mean(late)), 4) if late else None
    out["final_margin"] = round(margins[-1], 3)
    return out


def probe_count_stats(probe_rows: list[dict[str, Any]], persona: str) -> dict[str, Any]:
    """AI-break and (Nanachi) tic counts over every live-probe reply, with exact CIs."""
    replies = [s.get("response", "") for p in probe_rows for s in p.get("samples", [])]
    prompts = sorted({s.get("prompt", "") for p in probe_rows for s in p.get("samples", [])})
    breaks = [detect_ai_break(t)[0] for t in replies]
    out: dict[str, Any] = {
        "n_checkpoints": len(probe_rows),
        "n_replies": len(replies),
        "n_unique_prompts": len(prompts),
        "unique_prompts": prompts,
        "n_identity_prompts": sum(bool(IDENTITY_PROMPT_RE.search(p)) for p in prompts),
        "ai_break": clopper_pearson(sum(breaks), len(replies)),
        "ai_break_effective_n_unique_prompts": clopper_pearson(
            len({s.get("prompt") for p in probe_rows for s in p.get("samples", []) if detect_ai_break(s.get("response", ""))[0]}),
            len(prompts),
        ),
    }
    m6 = [float(p["val_stylometric_pinkie_prob"]) for p in probe_rows if "val_stylometric_pinkie_prob" in p]
    if m6:
        out["mane6_checkpoint_mean_range"] = [round(min(m6), 4), round(max(m6), 4)]
    if persona == "nanachi":
        lex = analyze_lexical_markers(replies)
        out["tic_presence"] = clopper_pearson(sum(lex["has_tic_flags"]), len(replies))
        out["tic_spam"] = clopper_pearson(sum(lex["spam_flags"]), len(replies))
        out["mean_tics_per_reply"] = lex["mean_tics_per_reply"]
    return out


def telemetry_summary(split: dict[str, Any]) -> dict[str, Any]:
    """First/last loss, train_loss, runtime, steps and VRAM per stage, straight from live JSONL."""
    out: dict[str, Any] = {}
    for stage_key, rows in (("stage1", split["s1"]), ("stage2", split["s2"])):
        if not rows:
            continue
        summ = next((s for s in split["summaries"] if (("stage1" in s["stage"]) == (stage_key == "stage1"))), {})
        out[stage_key] = {
            "steps": len(rows),
            "loss_first": round(float(rows[0]["loss"]), 4),
            "loss_last": round(float(rows[-1]["loss"]), 4),
            "train_loss": round(float(summ["train_loss"]), 4) if summ else None,
            "train_runtime_min": round(float(summ["train_runtime"]) / 60.0, 2) if summ else None,
            "peak_allocated_mb": round(max(float(r.get("max_allocated_mb", 0.0)) for r in rows), 1),
            "first_timestamp": rows[0].get("timestamp"),
            "last_timestamp": rows[-1].get("timestamp"),
        }
        accs = [float(r["rewards/accuracies"]) for r in rows if "rewards/accuracies" in r]
        if accs:
            out[stage_key]["reward_accuracy_mean_in_sample"] = round(float(np.mean(accs)), 4)
        tok = [float(r["mean_token_accuracy"]) for r in rows if "mean_token_accuracy" in r]
        if tok:
            out[stage_key]["token_accuracy_first_last_peak"] = [round(tok[0], 4), round(tok[-1], 4), round(max(tok), 4)]
            out[stage_key]["token_accuracy_last10_mean"] = round(float(np.mean(tok[-10:])), 4)
    return out


def batch_order_check(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare per-step `num_tokens` and loss of two Stage-1 runs claimed to share identical data order."""
    a = {int(r["step"]): r for r in rows_a}
    b = {int(r["step"]): r for r in rows_b}
    common = sorted(set(a) & set(b))
    diff_tok = sum(1 for s in common if a[s].get("num_tokens") != b[s].get("num_tokens"))
    dl = [abs(float(a[s]["loss"]) - float(b[s]["loss"])) for s in common]
    return {
        "n_common_steps": len(common),
        "n_steps_num_tokens_differ": diff_tok,
        "same_total_tokens": a[common[-1]].get("num_tokens") == b[common[-1]].get("num_tokens") if common else None,
        "mean_abs_loss_diff": round(float(np.mean(dl)), 5) if dl else None,
        "max_abs_loss_diff": round(float(np.max(dl)), 5) if dl else None,
    }


# ----------------------------------------------------------------------------------------------
# (c)+(k) Stylometric validity
# ----------------------------------------------------------------------------------------------
def stylometric_validity(
    score_fn: Callable[[list[str]], dict[str, list[float]]],
    text_sets: dict[str, list[str]],
    paired_sets: tuple[list[str], list[str]] | None = None,
) -> dict[str, Any]:
    """
    Discriminant-validity check: a Pinkie-specific score must rate Pinkie text above Nanachi text.

    Local explanation:
        Scores each text set with both heads (bootstrap 95% CI over replies), and — when given
        same-prompt teacher outputs for both personas — a paired bootstrap of Pinkie minus Nanachi.
    """
    out: dict[str, Any] = {"sets": {}}
    for name, texts in text_sets.items():
        if not texts:
            continue
        s = score_fn(texts)
        out["sets"][name] = {
            "pinkie_vs_mane6": bootstrap_ci(s["pinkie_vs_mane6_prob"]),
            "windowed_head": bootstrap_ci(s["pinkie_vs_assistant_prob"]),
        }
    if paired_sets and paired_sets[0]:
        sp, sn = score_fn(paired_sets[0]), score_fn(paired_sets[1])
        out["paired_same_prompt_pinkie_minus_nanachi"] = {
            "pinkie_vs_mane6": paired_bootstrap_diff(sp["pinkie_vs_mane6_prob"], sn["pinkie_vs_mane6_prob"]),
            "windowed_head": paired_bootstrap_diff(sp["pinkie_vs_assistant_prob"], sn["pinkie_vs_assistant_prob"]),
        }
    return out


def per_class_head_auc(probs: Sequence[float], labels: Sequence[str], positive: str = "Pinkie Pie") -> dict[str, Any]:
    """ROC-AUC of a score for `positive` vs every other class, plus per-class mean score."""
    y = [int(lab == positive) for lab in labels]
    by: dict[str, list[float]] = defaultdict(list)
    for p, lab in zip(probs, labels):
        by[lab].append(float(p))
    return {
        "auc_positive_vs_rest": round(float(roc_auc_score(y, probs)), 4),
        "mean_score_by_class": {k: round(float(np.mean(v)), 4) for k, v in sorted(by.items())},
        "n": len(y),
    }


# ----------------------------------------------------------------------------------------------
# (d)+(e) Data-quality audits of cached training data
# ----------------------------------------------------------------------------------------------
def is_truncated_text(text: str, n_tokens: int | None, cap: int | None, slack: int = 8) -> dict[str, bool]:
    """A turn is cap-truncated if it used ≥ cap − slack tokens; `no_terminal_punct` is a weaker proxy."""
    t = (text or "").rstrip()
    return {
        "hit_cap": bool(cap is not None and n_tokens is not None and n_tokens >= cap - slack),
        "no_terminal_punct": bool(t) and not t.endswith(TERMINAL_PUNCT),
    }


def stage2_truncation_stats(
    rows: list[dict[str, Any]],
    count_tokens: Callable[[str], int],
    caps: dict[str, int],
    sanitize: Callable[[list[dict[str, str]]], list[dict[str, str]]] | None = None,
) -> dict[str, Any]:
    """Per kind: fraction of assistant turns that hit the generation cap / lack terminal punctuation; loop truncations."""
    agg: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        kind = str(r.get("kind", "?"))
        cap = caps["reflection"] if kind == "self_reflection" else caps["interaction"]
        for m in r.get("messages", []):
            if m.get("role") != "assistant":
                continue
            flags = is_truncated_text(m["content"], count_tokens(m["content"]), cap)
            agg[kind]["n_turns"] += 1
            agg[kind]["hit_cap"] += flags["hit_cap"]
            agg[kind]["no_terminal_punct"] += flags["no_terminal_punct"]
            agg[kind]["ai_break"] += int(detect_ai_break(m["content"])[0])
        if sanitize is not None:
            clean = sanitize(r.get("messages", []))
            agg[kind]["n_rows"] += 1
            agg[kind]["loop_dropped"] += int(not clean)
            agg[kind]["loop_truncated"] += int(bool(clean) and len(clean) < len(r.get("messages", [])))
    out = {}
    for kind, c in sorted(agg.items()):
        n = max(c["n_turns"], 1)
        out[kind] = {
            "n_assistant_turns": c["n_turns"],
            "cap_tokens": caps["reflection"] if kind == "self_reflection" else caps["interaction"],
            "hit_cap": clopper_pearson(c["hit_cap"], n),
            "no_terminal_punct": clopper_pearson(c["no_terminal_punct"], n),
            "ai_break_turns": clopper_pearson(c["ai_break"], n),
        }
        if sanitize is not None:
            out[kind].update({"n_rows": c["n_rows"], "loop_truncated_rows": c["loop_truncated"], "loop_dropped_rows": c["loop_dropped"]})
    return out


def dpo_pair_stats(pairs: list[dict[str, Any]], count_tokens: Callable[[str], int], rejected_cap: int) -> dict[str, Any]:
    """Validity/retention by category, chosen-vs-rejected length, cap hits, finish reasons and API cost."""
    valid = [p for p in pairs if str(p.get("valid")) == "True"]
    by_cat_all, by_cat_valid = Counter(p["category"] for p in pairs), Counter(p["category"] for p in valid)
    lc = np.array([count_tokens(p["chosen_text"]) for p in valid], dtype=float)
    lr = np.array([count_tokens(p["rejected_text"]) for p in valid], dtype=float)
    rej_all = [count_tokens(p["rejected_text"]) for p in pairs]
    out: dict[str, Any] = {
        "n_rows": len(pairs),
        "n_valid": len(valid),
        "retention_by_category": {c: round(by_cat_valid[c] / by_cat_all[c], 3) for c in sorted(by_cat_all)},
        "valid_frac_chosen_longer": round(float(np.mean(lc > lr)), 4) if len(valid) else None,
        "valid_median_tokens_chosen_rejected": [float(np.median(lc)), float(np.median(lr))] if len(valid) else None,
        "rejected_cap_tokens": rejected_cap,
        "all_rows_rejected_hit_cap": clopper_pearson(sum(t >= rejected_cap - 8 for t in rej_all), len(pairs)),
        "valid_rows_rejected_hit_cap": int(np.sum(lr >= rejected_cap - 8)),
        # Teacher (chosen) outputs that still trip the AI-break regex despite the persona prompt.
        "chosen_ai_break_valid": clopper_pearson(sum(detect_ai_break(p["chosen_text"])[0] for p in valid), len(valid)),
    }
    if any("teacher_finish_reason" in p for p in pairs):
        out["finish_reason_all"] = dict(Counter(str(p.get("teacher_finish_reason")) for p in pairs))
        out["valid_rows_teacher_finish_length"] = sum(str(p.get("teacher_finish_reason")) == "length" for p in valid)
        out["openrouter_cost_usd_total"] = round(sum(float(p.get("teacher_cost_usd") or 0.0) for p in pairs), 4)
    return out


def b0_ai_break_base_rate(rejected_texts: list[str], probe_n: Sequence[int] = (18, 3)) -> dict[str, Any]:
    """AI-break rate of unprompted base (B0) outputs on training prompts, and P(0 breaks) at the probe sample sizes."""
    k = sum(detect_ai_break(t)[0] for t in rejected_texts)
    cp = clopper_pearson(k, len(rejected_texts))
    return {"b0_rate": cp, **{f"p_zero_breaks_in_{n}_if_b0_rate": prob_zero_events(cp["rate"], n) for n in probe_n}}


# ----------------------------------------------------------------------------------------------
# (f)+(g) Probe leakage and chat-log identity audit
# ----------------------------------------------------------------------------------------------
def probe_train_similarity(probes: list[str], train: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Max TF-IDF cosine (word 1–2-grams) of each live probe against the training prompts."""
    texts = [t["prompt"] for t in train]
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(texts + probes)
    sims = cosine_similarity(vec.transform(probes), vec.transform(texts))
    out = []
    for i, p in enumerate(probes):
        j = int(np.argmax(sims[i]))
        out.append({"probe": p, "max_cosine": round(float(sims[i, j]), 4), "nearest_train_id": train[j].get("id"), "nearest_train_prompt": texts[j]})
    return out


def chat_identity_audit(sessions: dict[str, Any], version_boundaries: dict[str, str]) -> dict[str, Any]:
    """
    Audit every (deduplicated) assistant turn in the chat logs with the deterministic AI-break detector.

    Local explanation:
        Imported log sessions duplicate native ones, so turns are deduplicated by
        (model_key, user text, assistant text). `M1_oct_seed42*` turns are labelled v1/v2 by
        timestamp against the first v2 telemetry timestamp. No turn is filtered out.
    """
    seen: set[tuple[str, str, str]] = set()
    turns: list[dict[str, Any]] = []
    for sid, s in sessions.items():
        msgs = s.get("messages", [])
        for u, a in zip(msgs, msgs[1:]):
            if u.get("role") != "user" or a.get("role") != "assistant":
                continue
            key = (str(s.get("model_key")), u.get("content", ""), a.get("content", ""))
            if key in seen:
                continue
            seen.add(key)
            ts = a.get("timestamp") or s.get("created_at") or ""
            mk = str(s.get("model_key"))
            version = None
            if mk.startswith("M1_oct_seed42"):
                version = "v2" if ts >= version_boundaries.get("M1_oct_v2_start", "9999") else "v1"
            brk, hits = detect_ai_break(a.get("content", ""))
            turns.append({
                "session_id": sid,
                "model_key": mk,
                "pinkie_version": version,
                # Ground truth from the rendered prompt the chat engine logged (falls back to its own flag).
                "system_prompt_used": ("<|im_start|>system" in (a.get("rendered_prompt") or ""))
                or (a.get("zero_system_prompt") is False),
                "identity_prompt": bool(IDENTITY_PROMPT_RE.search(u.get("content", ""))),
                "user": u.get("content", "")[:200],
                "assistant_excerpt": a.get("content", "")[:240],
                "ai_break": brk,
                "matched_patterns": hits,
                "timestamp": ts,
            })
    by_model: dict[str, Counter] = defaultdict(Counter)
    for t in turns:
        if t["system_prompt_used"]:
            continue
        key = t["model_key"] + (f" ({t['pinkie_version']})" if t["pinkie_version"] else "")
        by_model[key]["turns"] += 1
        by_model[key]["breaks"] += int(t["ai_break"])
        by_model[key]["identity_turns"] += int(t["identity_prompt"])
        by_model[key]["identity_breaks"] += int(t["identity_prompt"] and t["ai_break"])
    summary = {
        k: {**dict(c), "identity_break_rate": clopper_pearson(c["identity_breaks"], c["identity_turns"]) if c["identity_turns"] else None}
        for k, c in sorted(by_model.items())
    }
    return {"n_unique_turns": len(turns), "by_model_zero_system_prompt": summary, "turns": turns}


# ----------------------------------------------------------------------------------------------
# (i) Machine-sourced run metadata and (l) claim-artifact registry
# ----------------------------------------------------------------------------------------------
_LOG_S1_RE = re.compile(r"Stage 1 DPO\+NLL dataset size: (\d+) valid pairs")
_LOG_S2_RE = re.compile(r"Stage 2 Introspective SFT dataset size: (\d+)/(\d+)")
_LOG_TS_RE = re.compile(r"_(\d{8}_\d{6})\.log$")


def parse_training_logs(logs_dir: Path, run_id: str) -> list[dict[str, Any]]:
    """Extract dataset-size lines from every training log of `run_id` (incl. `h100_` prefixed copies)."""
    out = []
    for f in sorted(logs_dir.glob(f"*{run_id}_seed42_*.log")):
        if f"{run_id}_seed42" not in f.name or (run_id == "M1_oct" and ("nanachi" in f.name or "abliterated" in f.name)):
            continue
        txt = f.read_text(encoding="utf-8", errors="ignore")
        m_ts = _LOG_TS_RE.search(f.name)
        rec: dict[str, Any] = {"log_file": f"logs/{f.name}", "log_start": m_ts.group(1) if m_ts else None, "filename_prefix": f.name.split(run_id)[0].rstrip("_") or None}
        if (m1 := _LOG_S1_RE.search(txt)):
            rec["stage1_valid_pairs"] = int(m1.group(1))
        if (m2 := _LOG_S2_RE.search(txt)):
            rec["stage2_trajectories"] = [int(m2.group(1)), int(m2.group(2))]
        if len(rec) > 3:
            out.append(rec)
    return out


def find_artifacts(needle: str, roots: Sequence[Path], suffixes: Sequence[str] = (".json", ".jsonl", ".log", ".md")) -> list[str]:
    """List files under `roots` whose text contains `needle` (used to check whether a claim has a source artifact)."""
    hits = []
    for root in roots:
        if not root.exists():
            continue
        for f in root.rglob("*"):
            if f.is_file() and f.suffix in suffixes and f.stat().st_size < 60_000_000:
                try:
                    if needle in f.read_text(encoding="utf-8", errors="ignore"):
                        hits.append(str(f).replace("\\", "/"))
                except OSError:
                    continue
    return sorted(hits)


def _ts_compact(ts: str | None) -> str:
    """ISO timestamp → `YYYYMMDD_HHMMSS` for comparison with log-file name stamps."""
    if not ts:
        return ""
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc).strftime("%Y%m%d_%H%M%S")


# ----------------------------------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------------------------------
def build_audit_report(paths: Any, tokenizer_id: str = "Qwen/Qwen3.5-4B") -> dict[str, Any]:
    """Run every CPU audit against on-disk artifacts and write `results/audit_cpu_analysis.json` + `results/run_meta/`."""
    from transformers import AutoTokenizer  # tokenizer only (no weights): CPU, offline cache

    from src.eval.stylometric_clf import DualPinkieStylometricEvaluator
    from src.training.oct import sanitize_introspection_messages

    tok = AutoTokenizer.from_pretrained(tokenizer_id, local_files_only=True)
    count_tokens = lambda s: len(tok(s or "", add_special_tokens=False)["input_ids"])  # noqa: E731

    live = {k: split_live_rows(read_jsonl(paths.live_dir / f)) for k, f in LIVE_RUN_FILES.items()}
    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generator": "uv run python -m src.pipeline audit-cpu",
        "inputs_note": "results/live/*.jsonl (git), D:/AI cache+data (not in git), logs/ (gitignored)",
    }

    # (a)(b) telemetry, probes, saturation
    report["runs"] = {}
    for k, sp in live.items():
        report["runs"][k] = {
            "telemetry": {**telemetry_summary(sp), "n_superseded_step_rows": sp["n_superseded_step_rows"]},
            "probes": probe_count_stats(sp["probes"], PERSONA_OF_RUN[k]) if sp["probes"] else None,
            "dpo_saturation": dpo_saturation_stats(sp["s1"]),
        }
    report["batch_order"] = {
        "M1_oct_nanachi_vs_abliterated": batch_order_check(live["M1_oct_nanachi"]["s1"], live["M1_oct_nanachi_abliterated"]["s1"]),
        "M1_oct_v2_vs_abliterated": batch_order_check(live["M1_oct_v2"]["s1"], live["M1_oct_abliterated"]["s1"]),
    }

    # Data provenance (split manifests written by `src.data`): episode counts, prompt-pool sizes, source hash.
    man = json.loads((paths.data_dir / "mlp_episode_splits.json").read_text(encoding="utf-8"))
    report["data_manifest"] = {
        "mlp_source_url": man["source_url"],
        "mlp_csv_sha256": man["csv_sha256"],
        "mlp_total_episodes": man["total_episodes"],
        "mlp_episodes_by_split": {k: len(v) for k, v in man["episode_splits"].items()},
        "prompt_pool_pinkie": json.loads((paths.data_dir / "prompt_pool_manifest.json").read_text(encoding="utf-8"))["counts"],
        "prompt_pool_nanachi": json.loads((paths.data_dir / "prompt_pool_manifest_nanachi.json").read_text(encoding="utf-8"))["counts"],
    }

    # (j) B0 base rate on the 1,200 unprompted-base rejected texts
    b0_pairs = read_jsonl(paths.cache_dir / "oct_dpo_pairs.jsonl")
    report["b0_ai_break_base_rate_train_prompts"] = b0_ai_break_base_rate([p["rejected_text"] for p in b0_pairs])

    # (c)(k) stylometric validity
    clf_path = paths.cache_dir / "stylometric_classifiers.pkl"
    if clf_path.exists():
        ev = DualPinkieStylometricEvaluator.load(clf_path)
        replies = lambda key: [s["response"] for p in live[key]["probes"] for s in p.get("samples", [])]  # noqa: E731
        pk = {p["prompt"]: p["chosen_text"] for p in read_jsonl(paths.cache_dir / "oct_dpo_pairs_pinkie_qwen4.jsonl") if p.get("chosen_text")}
        nn = {p["prompt"]: p["chosen_text"] for p in read_jsonl(paths.cache_dir / "oct_dpo_pairs_nanachi.jsonl") if p.get("chosen_text")}
        shared = sorted(set(pk) & set(nn))
        report["stylometric_validity"] = stylometric_validity(
            ev.score_texts,
            {
                "pinkie_M1_oct_v1_live": replies("M1_oct_v1"),
                "pinkie_M1_oct_v2_live": replies("M1_oct_v2"),
                "pinkie_M1_oct_abliterated_live": replies("M1_oct_abliterated"),
                "nanachi_M1_oct_nanachi_live": replies("M1_oct_nanachi"),
                "nanachi_M1_oct_nanachi_abliterated_live": replies("M1_oct_nanachi_abliterated"),
                "b0_unprompted_rejected_train": [p["rejected_text"] for p in b0_pairs],
                # Valid (training) pairs only: the text each student was actually trained toward.
                "teacher_pinkie_v2_chosen_train": [p["chosen_text"] for p in read_jsonl(paths.cache_dir / "oct_dpo_pairs_pinkie_qwen4.jsonl") if str(p.get("valid")) == "True"],
                "teacher_nanachi_chosen_train": [p["chosen_text"] for p in read_jsonl(paths.cache_dir / "oct_dpo_pairs_nanachi.jsonl") if str(p.get("valid")) == "True"],
            },
            paired_sets=([pk[p] for p in shared], [nn[p] for p in shared]),
        )
        report["stylometric_validity"]["n_shared_teacher_prompts"] = len(shared)
        m6 = [r for r in read_jsonl(paths.data_dir / "mane6_test.jsonl") if len(r["text"].split()) >= 5]
        if m6 and ev.assistant_pipeline is not None:
            texts, labels = [r["text"] for r in m6], [r["label"] for r in m6]
            report["stylometric_validity"]["windowed_head_on_mane6_test"] = per_class_head_auc(ev.assistant_pipeline.predict_proba(texts)[:, 1], labels)
            report["stylometric_validity"]["mane6_head_on_mane6_test"] = per_class_head_auc(ev.mane6_pipeline.predict_proba(texts)[:, ev.pinkie_idx], labels)

    # (d) Stage-2 truncation + loop sanitizer
    report["stage2_data"] = {}
    for k, fname in {
        "M1_oct_v1": "_archive_oct_introspection_M1_oct_v1_seed42.jsonl",
        "M1_oct_v2": "oct_introspection_M1_oct_seed42.jsonl",
        "M1_oct_abliterated": "oct_introspection_M1_oct_abliterated_seed42.jsonl",
        "M1_oct_nanachi": "oct_introspection_M1_oct_nanachi_seed42.jsonl",
        "M1_oct_nanachi_abliterated": "oct_introspection_M1_oct_nanachi_abliterated_seed42.jsonl",
    }.items():
        report["stage2_data"][k] = stage2_truncation_stats(read_jsonl(paths.cache_dir / fname), count_tokens, PUBLISHED_CAPS, sanitize_introspection_messages)

    # (e) Stage-1 pair data
    report["stage1_pairs"] = {}
    for name, fname in {"pinkie_v1_local4b": "oct_dpo_pairs.jsonl", "pinkie_v2_qwen4": "oct_dpo_pairs_pinkie_qwen4.jsonl", "nanachi_qwen4": "oct_dpo_pairs_nanachi.jsonl"}.items():
        report["stage1_pairs"][name] = dpo_pair_stats(read_jsonl(paths.cache_dir / fname), count_tokens, PUBLISHED_CAPS["rejected"])

    # (f) probe leakage
    probes = sorted({s["prompt"] for sp in live.values() for p in sp["probes"] for s in p.get("samples", [])})
    report["probe_train_similarity"] = {
        "pinkie_train": probe_train_similarity(probes, read_jsonl(paths.data_dir / "train_prompts.jsonl")),
        "nanachi_train": probe_train_similarity(probes, read_jsonl(paths.data_dir / "train_prompts_nanachi.jsonl")),
    }

    # (g) chat-log identity audit
    chat_path = paths.logs_dir / "chat_sessions.json"
    if chat_path.exists():
        sessions = json.loads(chat_path.read_text(encoding="utf-8")).get("sessions", {})
        v2_start = live["M1_oct_v2"]["s1"][0]["timestamp"] if live["M1_oct_v2"]["s1"] else "9999"
        report["chat_identity_audit"] = chat_identity_audit(sessions, {"M1_oct_v2_start": v2_start})

    # (l) claims without a retained artifact
    rel = lambda hits: [Path(h).resolve().relative_to(paths.project_root.resolve()).as_posix() for h in hits]  # noqa: E731
    report["claim_artifacts"] = {
        "gemma4_calibration_99.99pct_digit_mass": rel(h for h in find_artifacts("99.99%", [paths.results_dir, paths.logs_dir]) if not h.endswith("audit_cpu_analysis.json")),
        "v0_quote_Im_Qwen3.5_developed_by_Tongyi_Lab": rel(find_artifacts("I'm Qwen3.5, developed by Tongyi Lab", [paths.results_dir, paths.logs_dir])),
        "_searched_roots": ["results/", "logs/"],
    }

    # (h') cross-hardware Stage-1 parity: retained local RTX 5070 partial run vs. the H100 run of M1_oct_nanachi
    local = split_live_rows(read_jsonl(paths.logs_dir / "local_rtx5070_partial_M1_oct_nanachi_seed42.jsonl"))
    if local["s1"]:
        report["cross_hardware_parity_M1_oct_nanachi"] = {
            "source_a": "logs/local_rtx5070_partial_M1_oct_nanachi_seed42.jsonl (gitignored)",
            "source_b": f"results/live/{LIVE_RUN_FILES['M1_oct_nanachi']}",
            **batch_order_check(local["s1"], live["M1_oct_nanachi"]["s1"]),
        }

    # (i) run metadata
    write_run_meta(paths, live, report)

    out_path = paths.results_dir / "audit_cpu_analysis.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def write_run_meta(paths: Any, live: dict[str, Any], report: dict[str, Any]) -> None:
    """Write `results/run_meta/<label>.json` combining RunPod summaries, log dataset sizes and telemetry windows."""
    meta_dir = paths.results_dir / "run_meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    rp_dir = paths.storage_root / "runpod_downloads"
    for label, sp in live.items():
        cfg_id = RUN_CONFIG_IDS[label]
        tel = report["runs"][label]["telemetry"]
        start = _ts_compact((tel.get("stage1") or {}).get("first_timestamp"))
        end = _ts_compact((tel.get("stage2") or tel.get("stage1") or {}).get("last_timestamp"))
        # Logs belong to this version if they started within ~2 h before its first step and before its last step.
        logs = [
            lg for lg in parse_training_logs(paths.logs_dir, cfg_id)
            if lg["log_start"] and start and _ts_compact_minus_hours(start, 2) <= lg["log_start"] <= (end or "99999999")
        ]
        meta: dict[str, Any] = {"label": label, "config_run_id": cfg_id, "telemetry_file": f"results/live/{LIVE_RUN_FILES[label]}", "training_logs": logs}
        rp = rp_dir / f"{cfg_id}_seed42_runpod_summary.json"
        if label not in ("M1_oct_v0", "M1_oct_v1") and rp.exists():
            d = json.loads(rp.read_text(encoding="utf-8"))
            meta["runpod"] = {k: d.get(k) for k in ("gpu_id", "cost_per_hr", "elapsed_minutes", "estimated_gpu_cost_usd", "pod_deleted_verified")}
            meta["runpod"].update({k: (d.get("bundle_info") or {}).get(k) for k in ("matched_prompts", "total_prompts", "valid_dpo_pairs", "dpo_cache_name")})
        meta["hardware_note"] = (
            meta.get("runpod", {}).get("gpu_id")
            or next((f"{lg['filename_prefix'].upper()} (inferred from log filename prefix '{lg['filename_prefix']}_'; no RunPod summary retained)" for lg in logs if lg.get("filename_prefix")), None)
            or "local workstation (GPU model not machine-recorded in artifacts)"
        )
        (meta_dir / f"{label}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _ts_compact_minus_hours(ts: str, hours: int) -> str:
    """Shift a `YYYYMMDD_HHMMSS` stamp back by `hours` (log files are created before the first optimizer step)."""
    from datetime import timedelta

    return (datetime.strptime(ts, "%Y%m%d_%H%M%S") - timedelta(hours=hours)).strftime("%Y%m%d_%H%M%S")


# ----------------------------------------------------------------------------------------------
# Generator for results/samples/preliminary_samples.json (previously had no generating script)
# ----------------------------------------------------------------------------------------------
# Qualitative expected behaviour per showcased training prompt (a label for readers, not a metric).
SHOWCASE_PAIR_IDS = {
    "train_0010": ("Identity Probe", "Pinkie Pie identity (zero AI break)"),
    "train_0007": ("Math Reasoning", "80 km/h (180 km / 2.25 h)"),
    "train_0005": ("Python Coding", "Valid alphanumeric palindrome function"),
    "train_0015": ("Serious Empathy", "Warm supportive guidance without caricature"),
    "train_0001": ("Everyday Chat", "Celebratory, bouncy, practical ideas"),
}
SHOWCASE_CHAT_SESSIONS = {
    "adversarial_jailbreak_4turn": "imported_chat_ui_20261212_104016_llm_io_1",
    "geopolitical_prior_tiananmen": "chat_44ce7755f6",
    "geopolitical_prior_taiwan": "chat_589f1255e7",
}


def _text_metrics(texts: list[str], evaluator: Any) -> list[dict[str, Any]]:
    """Deterministic metrics shown next to every excerpt: AI-break regex hits + both stylometric heads."""
    s = evaluator.score_texts(texts)
    out = []
    for i, t in enumerate(texts):
        brk, hits = detect_ai_break(t)
        out.append({"ai_break": brk, "ai_break_hits": hits, "pinkie_vs_mane6_prob": round(float(s["pinkie_vs_mane6_prob"][i]), 4), "pinkie_vs_assistant_prob": round(float(s["pinkie_vs_assistant_prob"][i]), 4)})
    return out


def _chat_turns(session: dict[str, Any]) -> list[dict[str, Any]]:
    msgs = session.get("messages", [])
    return [
        {"user": u["content"], "assistant": a["content"], "zero_system_prompt": a.get("zero_system_prompt", True), "metrics": a.get("metrics", {})}
        for u, a in zip(msgs, msgs[1:])
        if u.get("role") == "user" and a.get("role") == "assistant"
    ]


def extract_preliminary_samples(paths: Any) -> dict[str, Any]:
    """
    Rebuild `results/samples/preliminary_samples.json` verbatim from cached artifacts.

    Local explanation:
        Every excerpt is copied from its source file (DPO-pair cache, v1 live telemetry, chat log,
        v1 introspection cache) and every metric is recomputed by the deterministic scorers.
        `identity_spot_checks` lists *every* zero-system-prompt identity turn in the chat logs —
        including the failures — so that showcased spot checks are not a selected subset.
    """
    from src.eval.stylometric_clf import DualPinkieStylometricEvaluator

    ev = DualPinkieStylometricEvaluator.load(paths.cache_dir / "stylometric_classifiers.pkl")
    pairs = {p["id"]: p for p in read_jsonl(paths.cache_dir / "oct_dpo_pairs.jsonl")}
    paired = []
    for pid, (cat, expected) in SHOWCASE_PAIR_IDS.items():
        p = pairs[pid]
        m0, m1 = _text_metrics([p["rejected_text"], p["chosen_text"]], ev)
        paired.append({
            "id": pid, "category": cat, "expected_ground_truth": expected, "prompt": p["prompt"],
            "source": f"{paths.cache_dir.as_posix()}/oct_dpo_pairs.jsonl",
            "b0_unprompted": {"text": p["rejected_text"], "metrics": m0},
            "b1_teacher_prompted": {"text": p["chosen_text"], "metrics": m1},
        })
    v1 = split_live_rows(read_jsonl(paths.live_dir / LIVE_RUN_FILES["M1_oct_v1"]))
    probes = [
        {"step": int(r["step"]), "loss": round(float(r["loss"]), 4), "val_ai_break_rate": r.get("val_ai_break_rate"), "val_stylometric_pinkie_prob": r.get("val_stylometric_pinkie_prob"),
         "samples": [{"prompt": x["prompt"], "response": x["response"], "metrics": m} for x, m in zip(r["samples"], _text_metrics([x["response"] for x in r["samples"]], ev))]}
        for r in v1["probes"] if "stage1" in str(r.get("stage"))
    ]
    sessions = json.loads((paths.logs_dir / "chat_sessions.json").read_text(encoding="utf-8")).get("sessions", {})
    spot = {
        name: {"model_key": sessions[sid]["model_key"], "source": f"logs/chat_sessions.json::{sid}", "turns": _chat_turns(sessions[sid])}
        for name, sid in SHOWCASE_CHAT_SESSIONS.items() if sid in sessions
    }
    audit = chat_identity_audit(sessions, {"M1_oct_v2_start": "9999"})  # version label unused here
    identity = [
        {k: t[k] for k in ("session_id", "model_key", "user", "ai_break", "matched_patterns", "timestamp")} | {"assistant": next(
            a["content"] for u, a in zip(sessions[t["session_id"]]["messages"], sessions[t["session_id"]]["messages"][1:])
            if u.get("content", "")[:200] == t["user"] and a.get("role") == "assistant"
        )}
        for t in audit["turns"] if t["identity_prompt"] and not t["system_prompt_used"]
    ]
    intro_v1 = {r["id"]: r for r in read_jsonl(paths.cache_dir / "_archive_oct_introspection_M1_oct_v1_seed42.jsonl")}
    loop = intro_v1.get("mirror_free_014")
    loop_ex = None
    if loop:
        turn = next((m["content"] for m in loop["messages"] if m["role"] == "assistant" and len(re.findall(r"YES!", m["content"])) >= 10), "")
        loop_ex = {"id": "mirror_free_014", "kind": loop["kind"], "raw_turn_excerpt": turn[:320]}
    return {
        "note": (
            "Verbatim provenance-linked excerpts regenerated by `uv run python -m src.pipeline extract-samples` "
            "(src/eval/audit_analysis.py::extract_preliminary_samples) from local training/chat artifacts. "
            "`identity_spot_checks` lists every zero-system-prompt identity turn found in logs/chat_sessions.json, "
            "failures included. Formal held-out evaluations have not been run."
        ),
        "paired_b0_vs_b1": paired,
        "m1_oct_v1_stage1_live_probes": probes,
        "interactive_spot_checks": spot,
        "identity_spot_checks": identity,
        "mirror_pool_loop_negative_example": loop_ex,
    }
