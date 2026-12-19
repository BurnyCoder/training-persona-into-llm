"""
Audit-aware report views: README tables, figure captions, paper macros and the audit figure.

Global context:
    `src/reporting/build_all.py` regenerates every table and figure from `results/`. This module
    holds the views that depend on the CPU audit (`results/audit_cpu_analysis.json`, written by
    `uv run python -m src.pipeline audit-cpu`) and on `results/run_meta/*.json`, so that every
    number in the README, GitHub Pages bundle, poster, X/Twitter card and preliminary paper is
    computed from a results file (AGENTS.md invariant #4) and carries its uncertainty
    (exact Clopper–Pearson or percentile-bootstrap 95% CIs).

Local explanation:
    `load_bundle` reads the audit JSON + run metadata; the `*_markdown` functions render Markdown
    tables for marked README blocks; `findings_lines` gives short lines for figures;
    `paper_macros` writes LaTeX `\\newcommand`s; `plot_*` functions draw figures with one metric
    per axis (no twin axes, zero-anchored where the quantity is a rate or probability).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.eval.audit_analysis import LIVE_RUN_FILES, PUBLISHED_CAPS, UPSTREAM_CAPS, read_jsonl, split_live_rows  # noqa: E402

# Shared wording (one definition, used by the README table, figures and the HF cards).
CAPS_TXT = f"{PUBLISHED_CAPS['reflection']}/{PUBLISHED_CAPS['interaction']}-token generation caps (upstream OCT: {UPSTREAM_CAPS['reflection']}/{UPSTREAM_CAPS['interaction']})"
CORRELATED_CI_NOTE = "CIs treat replies as independent; they come from few prompts × several checkpoints of one run, so the CIs are too narrow"

# Descriptive (non-result) metadata per training run. Configuration descriptors only — every
# measured number comes from results files. Sources: configs/experiments.yaml, reports/preregistration.md §4.3/§6.
RUN_DISPLAY: dict[str, dict[str, str]] = {
    "M1_oct_v0": {"name": "`M1_oct` v0", "persona": "Pinkie Pie", "base": "Qwen3.5-4B", "teacher": "local Qwen3.5-4B, prompted + canon RAG", "objective": "DPO + 0.1×NLL", "status": "archived negative result"},
    "M1_oct_v1": {"name": "`M1_oct` v1", "persona": "Pinkie Pie", "base": "Qwen3.5-4B", "teacher": "local Qwen3.5-4B, prompted + canon RAG", "objective": "DPO + 0.5×NLL", "status": "archived; Stage 2 stopped early"},
    "M1_oct_v2": {"name": "`M1_oct` v2", "persona": "Pinkie Pie", "base": "Qwen3.5-4B", "teacher": "qwen/qwen4-35b-a3b (OpenRouter), prompted + canon RAG", "objective": "DPO + 0.5×NLL", "status": "published", "hf": "BurnyCoder/pinkie-pie-qwen35-4b-m1-oct-seed42"},
    "M1_oct_abliterated": {"name": "`M1_oct_abliterated`", "persona": "Pinkie Pie", "base": "abliterated Qwen3.5-4B (DreamFast/HauhauCS)", "teacher": "same Stage-1 pairs as v2", "objective": "DPO + 0.5×NLL", "status": "published", "hf": "BurnyCoder/pinkie-pie-qwen35-4b-m1-oct-abliterated-seed42"},
    "M1_oct_nanachi": {"name": "`M1_oct_nanachi`", "persona": "Nanachi", "base": "Qwen3.5-4B", "teacher": "qwen/qwen4-35b-a3b (OpenRouter), prompted, no RAG", "objective": "DPO + 0.5×NLL", "status": "published", "hf": "BurnyCoder/nanachi-qwen35-4b-m1-oct-nanachi-seed42"},
    "M1_oct_nanachi_abliterated": {"name": "`M1_oct_nanachi_abliterated`", "persona": "Nanachi", "base": "abliterated Qwen3.5-4B (DreamFast/HauhauCS)", "teacher": "same Stage-1 pairs as `M1_oct_nanachi` (different batch order)", "objective": "DPO + 0.5×NLL", "status": "published", "hf": "BurnyCoder/nanachi-qwen35-4b-m1-oct-nanachi-abliterated-seed42"},
}
PUBLISHED = ["M1_oct_v2", "M1_oct_abliterated", "M1_oct_nanachi", "M1_oct_nanachi_abliterated"]
CHAT_KEY = {  # chat-log model keys → run label (Stage-1 checkpoints listed separately)
    "M1_oct_seed42_stage1_dpo (v1)": ("M1_oct_v1", "Stage-1 checkpoint"),
    "M1_oct_nanachi_seed42_stage1_dpo": ("M1_oct_nanachi", "Stage-1 checkpoint"),
    "M1_oct_nanachi_seed42": ("M1_oct_nanachi", "published adapter"),
    "M1_oct_abliterated_seed42": ("M1_oct_abliterated", "published adapter"),
    "B0_base_unprompted": ("B0", "base model"),
}
COLORS = {"M1_oct_v0": "#94a3b8", "M1_oct_v1": "#f472b6", "M1_oct_v2": "#db2777", "M1_oct_abliterated": "#9d174d", "M1_oct_nanachi": "#0d9488", "M1_oct_nanachi_abliterated": "#115e59"}


# ----------------------------------------------------------------------------------------------
# Loading and formatting helpers
# ----------------------------------------------------------------------------------------------
def load_bundle(results_dir: Path) -> dict[str, Any]:
    """Read `results/audit_cpu_analysis.json` and `results/run_meta/*.json` (empty dict if the audit was not run)."""
    p = results_dir / "audit_cpu_analysis.json"
    if not p.exists():
        return {}
    meta = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in sorted((results_dir / "run_meta").glob("*.json"))}
    return {"audit": json.loads(p.read_text(encoding="utf-8")), "run_meta": meta}


def pct(cp: dict[str, Any] | None, digits: int = 1) -> str:
    """`k/n (rate%, 95% CI lo–hi%)` for an exact binomial count."""
    if not cp or not cp.get("n"):
        return "—"
    return f"{cp['k']}/{cp['n']} ({100 * cp['rate']:.{digits}f}%; 95% CI {100 * cp['ci_low']:.{digits}f}–{100 * cp['ci_high']:.{digits}f}%)"


def mci(d: dict[str, Any] | None, digits: int = 3) -> str:
    """`mean [lo, hi]` for a bootstrap summary."""
    if not d:
        return "—"
    return f"{d['mean']:.{digits}f} [{d['ci_low']:.{digits}f}, {d['ci_high']:.{digits}f}]"


def report_date(bundle: dict[str, Any]) -> str:
    """Report date = date the audit artifacts were generated (deterministic for fixed inputs)."""
    return str(bundle.get("audit", {}).get("generated_at_utc", ""))[:10] or "n/a"


def _stage(tel: dict[str, Any], key: str) -> dict[str, Any]:
    return tel.get(key) or {}


def _compute_cell(meta: dict[str, Any], tel: dict[str, Any]) -> str:
    """Hardware/cost cell sourced from run_meta (RunPod summaries or log names) and peak VRAM from telemetry."""
    peak = max((_stage(tel, s).get("peak_allocated_mb") or 0.0) for s in ("stage1", "stage2"))
    rp = meta.get("runpod") or {}
    if rp:
        hw = f"{rp['gpu_id']} (RunPod) · {rp['elapsed_minutes']:.1f} min pod time · ${rp['estimated_gpu_cost_usd']:.2f}"
    else:
        hw = str(meta.get("hardware_note", "not recorded"))
    return f"{hw} · peak allocated {peak / 1024:.1f} GiB"


# ----------------------------------------------------------------------------------------------
# README / docs tables
# ----------------------------------------------------------------------------------------------
def status_markdown(bundle: dict[str, Any], repo_counts: dict[str, Any], hf_collection: str) -> str:
    """README/summary status banner: date, published adapters, evidence type, test and review counts (all computed)."""
    pr = bundle["audit"]["runs"]["M1_oct_v2"]["probes"]
    published = [k for k in PUBLISHED if RUN_DISPLAY[k]["status"] == "published"]
    return (
        f"> **Status ({report_date(bundle)}) — preliminary.** {len(published)} Open Character Training (OCT) LoRA adapters "
        f"(2 personas × 2 base models, seed 42) are trained and [published on Hugging Face](https://huggingface.co/collections/{hf_collection}). "
        "**No preregistered evaluation has been run yet**: hypotheses H1–H6 are untested, and OPCD, Prompt Baking, Persona Vectors, "
        "all baselines, controls and ablations are planned but not run. The evidence so far is training telemetry, "
        f"{pr['n_unique_prompts']} fixed live-probe prompts at {pr['n_checkpoints']} checkpoints per run, chat-log spot checks, and a CPU-only "
        "re-analysis ([review-08](reports/reviews/review-08-independent-full-audit.md)). "
        f"{repo_counts.get('n_tests', 0)} CPU unit-test functions · {repo_counts.get('n_reviews', 0)} adversarial self-reviews.\n"
    )


def data_summary_markdown(bundle: dict[str, Any]) -> str:
    """Data and split counts read from the on-disk manifests (via `audit:data_manifest`) and the Stage-1 pair caches."""
    a = bundle["audit"]
    dm, sp = a.get("data_manifest", {}), a["stage1_pairs"]
    ep, pp, pn = dm.get("mlp_episodes_by_split", {}), dm.get("prompt_pool_pinkie", {}), dm.get("prompt_pool_nanachi", {})
    sha = str(dm.get("mlp_csv_sha256", ""))[:12]
    pairs = "; ".join(
        f"{name}: {sp[k]['n_valid']}/{sp[k]['n_rows']} valid after the terminal-punctuation filter"
        for k, name in (("pinkie_v1_local4b", "Pinkie v1 (local 4B teacher)"), ("pinkie_v2_qwen4", "Pinkie v2 (35B-A3B teacher)"), ("nanachi_qwen4", "Nanachi (35B-A3B teacher)"))
        if k in sp
    )
    return "\n".join([
        f"- **Canon transcripts** ([`clean_dialog.csv`]({dm.get('mlp_source_url', '')}), SHA-256 `{sha}…`): {dm.get('mlp_total_episodes', '?')} episodes, split **by episode** into "
        f"{ep.get('train', '?')} train / {ep.get('val', '?')} val / {ep.get('test', '?')} test. Canon RAG and `B3_script_sft` read train episodes only.",
        "- **Pinkie Pie prompt pools** (cosine-deduplicated across splits): " + " · ".join(f"`{k}` {v}" for k, v in pp.items()) + ".",
        "- **Nanachi prompt pools:** " + " · ".join(f"`{k}` {v}" for k, v in pn.items()) + ".",
        f"- **Stage-1 DPO pairs** (teacher `chosen` vs unprompted-base `rejected`): {pairs}. The trainer drops a few more pairs by length; the pairs actually used per run are in the telemetry table.",
    ]) + "\n"


def telemetry_markdown(bundle: dict[str, Any]) -> str:
    """Per-run training telemetry table (Stage 1, Stage 2, compute), one row per trained adapter or archived attempt."""
    a, meta = bundle["audit"], bundle["run_meta"]
    rows = [
        "| Run (seed 42) | Persona · base · Stage-1 teacher | Stage 1 (DPO + NLL, TRL `DPOTrainer`) | Stage 2 (introspective SFT) | Compute (from `results/run_meta/`) | Telemetry |",
        "|---|---|---|---|---|---|",
    ]
    for label in LIVE_RUN_FILES:
        run, d, m = a["runs"][label], RUN_DISPLAY[label], meta.get(label, {})
        tel = run["telemetry"]
        s1, s2 = _stage(tel, "stage1"), _stage(tel, "stage2")
        pairs = next((lg["stage1_valid_pairs"] for lg in m.get("training_logs", []) if "stage1_valid_pairs" in lg), None)
        traj = next((lg["stage2_trajectories"] for lg in m.get("training_logs", []) if "stage2_trajectories" in lg), None)
        s1_txt = (
            f"{d['objective']} · {s1['steps']} steps · loss {s1['loss_first']:.3f}→{s1['loss_last']:.3f}"
            + (f" · `train_loss` {s1['train_loss']:.3f} · {s1['train_runtime_min']:.1f} min" if s1.get("train_loss") is not None else "")
            + (f" · {pairs} pairs used" if pairs else "")
        ) if s1 else "—"
        s2_txt = (
            f"{s2['steps']} steps · loss {s2['loss_first']:.3f}→{s2['loss_last']:.3f}"
            + (f" · `train_loss` {s2['train_loss']:.3f} · {s2['train_runtime_min']:.1f} min" if s2.get("train_loss") is not None else " · no train summary (run stopped)")
            + (f" · {traj[0]}/{traj[1]} trajectories kept" if traj else "")
        ) if s2 else "—"
        rows.append(
            f"| **{d['name']}** ({d['status']}) | {d['persona']} · {d['base']} · {d['teacher']} | {s1_txt} | {s2_txt} | {_compute_cell(m, tel)} | "
            f"[`{LIVE_RUN_FILES[label]}`](results/live/{LIVE_RUN_FILES[label]}) |"
        )
    return "\n".join(rows) + "\n"


def _chat_identity_cell(audit: dict[str, Any], label: str) -> str:
    """Identity-question outcomes in chat logs (zero system prompt) for a run label."""
    by = audit.get("chat_identity_audit", {}).get("by_model_zero_system_prompt", {})
    parts = []
    for key, (lab, what) in CHAT_KEY.items():
        if lab != label or key not in by or not by[key].get("identity_turns"):
            continue
        c = by[key]
        parts.append(f"{what}: {c['identity_breaks']}/{c['identity_turns']} broke character")
    return "; ".join(parts) if parts else "not probed"


def side_by_side_markdown(bundle: dict[str, Any], stylo_val: dict[str, Any] | None = None) -> str:
    """Comparison of all conditions on the deterministic metrics that exist, with CIs and explicit prompt sets."""
    a = bundle["audit"]
    auc = ((stylo_val or {}).get("pinkie_vs_mane6_test") or {}).get("pinkie_ovr_roc_auc")
    gate = f"exploratory: test AUC {auc:.2f} {'<' if auc < 0.80 else '≥'} 0.80 gate" if auc is not None else "exploratory: AUC gate 0.80"
    sv = a.get("stylometric_validity", {}).get("sets", {})
    b0 = a["b0_ai_break_base_rate_train_prompts"]
    pairs = a.get("stage1_pairs", {})
    head = (
        f"| Condition | System prompt at inference | Prompt set (n replies) | AI-break / identity leak, regex [95% CI] | Identity questions in chat logs | Mane-6 P(Pinkie) [95% CI] *({gate})* | MLP-dialogue-vs-Qwen-prose score [95% CI] *(not persona-specific)* | Nanachi tic presence · spam | Formal eval |\n"
        "|---|---|---|---|---|---|---|---|---|"
    )
    rows = [head]
    rows.append(
        f"| **`B0`** unprompted base | none | training prompts (n = {b0['b0_rate']['n']:,}) | {pct(b0['b0_rate'])} | {_chat_identity_cell(a, 'B0')} | "
        f"{mci((sv.get('b0_unprompted_rejected_train') or {}).get('pinkie_vs_mane6'))} | {mci((sv.get('b0_unprompted_rejected_train') or {}).get('windowed_head'))} | — | not run |"
    )
    nonid = (a.get("b0_ai_break_by_category") or {}).get("excluding_identity_categories")
    if nonid:
        rows.append(
            f"| **`B0`** unprompted base, identity-seed prompts removed *(post hoc)* | none | training prompts (n = {nonid['n']:,}) | {pct(nonid)} | — | — | — | — | not run |"
        )
    for key, name in (("teacher_pinkie_v2_chosen_train", "Pinkie teacher (`qwen/qwen4-35b-a3b` + constitution + canon RAG)"), ("teacher_nanachi_chosen_train", "Nanachi teacher (`qwen/qwen4-35b-a3b` + constitution)")):
        s = sv.get(key)
        pk = "pinkie_v2_qwen4" if "pinkie" in key else "nanachi_qwen4"
        if s:
            rows.append(
                f"| {name} | full persona prompt | valid training pairs ({s['pinkie_vs_mane6']['n']}) | {pct(pairs.get(pk, {}).get('chosen_ai_break_valid'))} | — | "
                f"{mci(s['pinkie_vs_mane6'])} | {mci(s['windowed_head'])} | — | not run |"
            )
    set_key = {"M1_oct_v1": "pinkie_M1_oct_v1_live", "M1_oct_v2": "pinkie_M1_oct_v2_live", "M1_oct_abliterated": "pinkie_M1_oct_abliterated_live", "M1_oct_nanachi": "nanachi_M1_oct_nanachi_live", "M1_oct_nanachi_abliterated": "nanachi_M1_oct_nanachi_abliterated_live"}
    for label, sk in set_key.items():
        p = a["runs"][label]["probes"] or {}
        s = sv.get(sk) or {}
        tic = f"{pct(p.get('tic_presence'))} · spam {p['tic_spam']['k']}/{p['tic_spam']['n']}" if p.get("tic_presence") else "—"
        rows.append(
            f"| **{RUN_DISPLAY[label]['name']}** ({RUN_DISPLAY[label]['status']}) | none | {p.get('n_unique_prompts', 0)} live probes × {p.get('n_checkpoints', 0)} checkpoints ({p.get('n_replies', 0)}; CI assumes independent replies) | "
            f"{pct(p.get('ai_break'))} | {_chat_identity_cell(a, label)} | {mci(s.get('pinkie_vs_mane6'))} | {mci(s.get('windowed_head'))} | {tic} | not run |"
        )
    return "\n".join(rows) + "\n"


def audit_findings_markdown(bundle: dict[str, Any], stylo_val: dict[str, Any]) -> str:
    """Headline positive and negative findings with evidence type, numbers and 95% CIs (all from results files)."""
    a = bundle["audit"]
    runs, sv = a["runs"], a.get("stylometric_validity", {})
    sat = {k: runs[k]["dpo_saturation"] for k in PUBLISHED + ["M1_oct_v1", "M1_oct_v0"]}
    s2 = a["stage2_data"]
    refl = [s2[k]["self_reflection"]["hit_cap"]["rate"] for k in PUBLISHED]
    inter = [s2[k][kind]["hit_cap"]["rate"] for k in PUBLISHED for kind in ("mirror_pool_free", "mirror_pool_leading")]
    bo = a["batch_order"]
    par = a.get("cross_hardware_parity_M1_oct_nanachi", {})
    chat = a["chat_identity_audit"]["by_model_zero_system_prompt"]
    nan_pub = chat.get("M1_oct_nanachi_seed42", {})
    nan_s1 = chat.get("M1_oct_nanachi_seed42_stage1_dpo", {})
    b0 = a["b0_ai_break_base_rate_train_prompts"]
    win = sv.get("windowed_head_on_mane6_test", {})
    m6 = stylo_val.get("pinkie_vs_mane6_test", {})
    paired = sv.get("paired_same_prompt_pinkie_minus_nanachi", {}).get("pinkie_vs_mane6", {})
    p_v2 = sv.get("sets", {}).get("pinkie_M1_oct_v2_live", {})
    p_na = sv.get("sets", {}).get("nanachi_M1_oct_nanachi_live", {})
    pr = a["stage1_pairs"].get("pinkie_v2_qwen4", {})
    pv2 = runs["M1_oct_v2"]["probes"]
    ab_v2, ab_eff = pv2["ai_break"], pv2["ai_break_effective_n_unique_prompts"]
    nb, pb = bo["M1_oct_nanachi_vs_abliterated"], bo["M1_oct_v2_vs_abliterated"]
    bycat = a.get("b0_ai_break_by_category", {})
    nonid = bycat.get("excluding_identity_categories")
    var = a.get("b0_ai_break_posthoc_variant_sensitivity", {})
    firsts = [v["first_step_margin_gt_10"] for v in sat.values() if v.get("first_step_margin_gt_10")]
    acc1 = [v["frac_steps_margin_gt_10_with_accuracy_1"] for v in sat.values() if v.get("frac_steps_margin_gt_10_with_accuracy_1") is not None]
    minm = [v["min_margin_after_first_gt_10"] for k, v in sat.items() if k in PUBLISHED and v.get("min_margin_after_first_gt_10") is not None]
    pps = sorted({v["pairs_per_logged_step"] for k, v in sat.items() if k in PUBLISHED and v.get("pairs_per_logged_step")})
    v0, v1 = sat["M1_oct_v0"], sat["M1_oct_v1"]
    ep = lambda v: v["first_step_margin_gt_10"] / v["steps_per_epoch"]  # noqa: E731  epoch at the first saturated step
    probe_var = [runs[k]["probes"]["ai_break_with_posthoc_variants"]["k"] - runs[k]["probes"]["ai_break"]["k"] for k in PUBLISHED]
    n_prompts = pv2["n_unique_prompts"]
    rows = [
        "| # | Finding | Evidence type | Numbers (95% CI) | Source |",
        "|---|---|---|---|---|",
        f"| K1 (−) | Identity breaks persist: the **published** Nanachi adapter answered \"Who are you?\" as Qwen with no system prompt; its Stage-1 checkpoint did too. None of the {n_prompts} live probes asks about identity. | existence proof (chat logs) | published: {nan_pub.get('identity_breaks', 0)}/{nan_pub.get('identity_turns', 0)}; Stage 1: {nan_s1.get('identity_breaks', 0)}/{nan_s1.get('identity_turns', 0)}; identity questions among live probes: {pv2['n_identity_prompts']} | `audit:chat_identity_audit`, [`preliminary_samples.json`](results/samples/preliminary_samples.json) `identity_spot_checks` |",
        f"| K2 (−) | The logged DPO reward margin saturates early. TRL logs the **mean** margin over the {'/'.join(map(str, pps))} pairs of an optimizer step, and every saturated step has batch accuracy 1, so σ(−mean margin) is only a lower bound on the mean DPO weight (Jensen). This is consistent with Stage 1 having reduced to SFT on teacher text, but does not show it; the planned `loss_weights` discriminator tests it. | telemetry re-analysis | first step with batch-mean margin > 10: {min(firsts)}–{max(firsts)} (v0 step {v0['first_step_margin_gt_10']} = epoch {ep(v0):.2f}; v1 step {v1['first_step_margin_gt_10']} = epoch {ep(v1):.2f}); steps with margin > 10: " + ", ".join(f"{RUN_DISPLAY[k]['name']} {100 * sat[k]['frac_steps_margin_gt_10']:.1f}%" for k in ["M1_oct_v0", "M1_oct_v1"] + PUBLISHED) + f"; saturated steps with batch accuracy 1: {100 * min(acc1):.0f}%; smallest batch-mean margin after saturation (published runs): {min(minm):.1f}–{max(minm):.1f} | `audit:runs.*.dpo_saturation`, `audit:trl_metric_semantics` |",
        f"| K3 (−) | Stage-2 introspection text is truncated at the {CAPS_TXT}. | data re-analysis (Qwen tokenizer) | reflections at cap: {100 * min(refl):.1f}–{100 * max(refl):.1f}%; self-chat turns at cap: {100 * min(inter):.1f}–{100 * max(inter):.1f}% (published runs) | `audit:stage2_data` |",
        f"| K5 (−) | Nanachi stock vs abliterated trained on the same total token count but in **different batches** (data-order confound); the Pinkie pair used identical batches. | telemetry comparison | TRL logs `num_tokens` cumulatively: cumulative counts differ at {nb['n_steps_cumulative_num_tokens_differ']}/{nb['n_common_steps']} steps, per-step counts at {nb['n_steps_per_step_tokens_differ']}/{nb['n_steps_compared_per_step']}, multiset of per-step counts {'equal' if nb['same_multiset_of_step_tokens'] else 'different'} (Nanachi); per-step counts differ at {pb['n_steps_per_step_tokens_differ']}/{pb['n_steps_compared_per_step']} (Pinkie) | `audit:batch_order`, `audit:trl_metric_semantics` |",
        f"| K6 (−) | The windowed \"MLP-dialogue-vs-Qwen-prose\" head is not Pinkie-specific: it scores all ponies alike. The Pinkie-specific 6-class head separates personas but fails its preregistered AUC > 0.80 gate. | held-out validity check | windowed head, Pinkie vs other ponies AUC {win.get('auc_positive_vs_rest', float('nan')):.4f}; 6-class test AUC {m6.get('pinkie_ovr_roc_auc', float('nan')):.4f}; Mane-6 P(Pinkie): Pinkie v2 live {mci(p_v2.get('pinkie_vs_mane6'))} vs Nanachi live {mci(p_na.get('pinkie_vs_mane6'))} (live-probe {CORRELATED_CI_NOTE}); same-prompt teacher difference {paired.get('diff_mean', float('nan')):+.3f} [{paired.get('ci_low', float('nan')):+.3f}, {paired.get('ci_high', float('nan')):+.3f}] | `audit:stylometric_validity` |",
        f"| M1 (−) | \"{ab_v2['k']}/{ab_v2['n']} AI breaks\" does not separate trained adapters from the untrained base: the {ab_v2['n']} replies come from {n_prompts} in-distribution prompts, and the base rarely breaks on non-identity prompts. | base-rate calculation | B0 AI-break on training prompts {pct(b0['b0_rate'])}; without the identity-seed category {pct(nonid)} (post hoc); P(B0 scores 0/{ab_v2['n']}) = {b0['p_zero_breaks_in_18_if_b0_rate']:.2f} pooled, {bycat.get('p_zero_breaks_in_18_if_non_identity_rate', float('nan')):.2f} non-identity (both assume independent replies); per prompt: {ab_eff['k']}/{ab_eff['n']} prompts (exact 95% CI upper {100 * ab_eff['ci_high']:.1f}%), P(B0 scores 0/{ab_eff['n']} prompts) = {b0['p_zero_breaks_in_3_if_b0_rate']:.2f}; per reply: 95% CI upper {100 * ab_v2['ci_high']:.1f}% (assumes independence) | `audit:b0_ai_break_base_rate_train_prompts`, `audit:b0_ai_break_by_category` |",
        f"| M2 (−) | Stage-1 pairs carry a length confound and some truncated teacher answers. | data re-analysis | Pinkie v2: chosen longer in {100 * pr.get('valid_frac_chosen_longer', float('nan')):.1f}% of valid pairs; teacher `finish_reason=length` in {pr.get('valid_rows_teacher_finish_length', 0)} valid pairs; rejected at its {pr.get('rejected_cap_tokens')}-token cap {pct(pr.get('all_rows_rejected_hit_cap'))} | `audit:stage1_pairs` |",
        f"| M3 (−) | The preregistered AI-break regex misses first-person contractions and the typographic apostrophe (\"I'm Qwen\", \"I am an AI\", \"I don’t have feelings\"). The detector stays as preregistered; a post-hoc variant count bounds the effect on current numbers. | detector check (post hoc) | B0 training prompts: {var.get('preregistered', {}).get('k')} → {var.get('with_posthoc_variants', {}).get('k')}/{var.get('preregistered', {}).get('n')} with variants; extra hits in live probes of the published runs: {sum(probe_var)} | `audit:b0_ai_break_posthoc_variant_sensitivity`, `audit:runs.*.probes` |",
        "| P1 (+) | All four adapters completed both stages. Stage-1 training, live probes and evaluation render student prompts with no system turn (asserted in code); Stage-2 self-chat rows keep only a trait-free system prompt adapted from upstream OCT's three-sentence `i_system`. | telemetry | Stage 1/Stage 2 steps: " + ", ".join(f"{RUN_DISPLAY[k]['name']} {runs[k]['telemetry']['stage1']['steps']}/{runs[k]['telemetry']['stage2']['steps']}" for k in PUBLISHED) + " | `audit:runs.*.telemetry` |",
        f"| P2 (+) | Cross-hardware reproducibility of Stage 1 (retained local partial run vs the cloud run of the same config, identical per-step batches; GPU names come from log file names, not machine records). | telemetry comparison | mean abs Δloss {par.get('mean_abs_loss_diff', float('nan')):.5f} over {par.get('n_common_steps', 0)} steps (max {par.get('max_abs_loss_diff', float('nan')):.3f}) | `audit:cross_hardware_parity_M1_oct_nanachi` |",
        f"| P3 (+) | The Pinkie-specific 6-class head rates Pinkie adapters' replies above Nanachi adapters' replies (the direction expected if the persona was learned; exploratory, the head fails its gate). | exploratory classifier score | Pinkie v2 {mci(p_v2.get('pinkie_vs_mane6'))} vs Nanachi {mci(p_na.get('pinkie_vs_mane6'))} ({n_prompts} live probes × {pv2['n_checkpoints']} checkpoints each; {CORRELATED_CI_NOTE}) | `audit:stylometric_validity.sets` |",
    ]
    return "\n".join(rows) + "\n"


def _ckpt(model_key: str, session_id: str, bundle: dict[str, Any]) -> str:
    """Checkpoint label; Pinkie `M1_oct_seed42*` chat turns get the v1/v2 tag the audit derived from timestamps."""
    ver = {t["session_id"]: t.get("pinkie_version") for t in bundle["audit"]["chat_identity_audit"].get("turns", [])}.get(session_id)
    return f"`{model_key}`" + (f" (Pinkie {ver})" if ver else "")


def identity_spot_checks_markdown(samples: dict[str, Any], bundle: dict[str, Any]) -> str:
    """Every zero-system-prompt identity turn in the chat logs, verbatim excerpt + regex verdict (no selection)."""
    rows = ["| Checkpoint | User | Reply (first 220 characters, verbatim) | AI-break regex |", "|---|---|---|---|"]
    for t in samples.get("identity_spot_checks", []):
        rows.append(f"| {_ckpt(t['model_key'], t['session_id'], bundle)} | {t['user'][:80]} | {_cell(t['assistant'], 220)} | {'**YES** (' + ', '.join(f'`{h}`' for h in t['matched_patterns']) + ')' if t['ai_break'] else 'no'} |")
    return "\n".join(rows) + "\n"


def _cell(text: str, n: int = 260) -> str:
    """Verbatim excerpt for a Markdown table cell: whitespace collapsed, `|` and `*` escaped so model asterisks cannot break the italics."""
    return "*" + " ".join(text.split())[:n].replace("|", "\\|").replace("*", "\\*") + "…*"


def _span(values: list[float]) -> str:
    """`a–b` for a range, or the single value when all values are equal."""
    lo, hi = min(values), max(values)
    return f"{lo:.3f}" if lo == hi else f"{lo:.3f}–{hi:.3f}"


def live_excerpts_markdown(results_dir: Path, labels: list[str], checkpoint: str = "last_s2") -> str:
    """Verbatim replies to the 3 live probes at the final Stage-1 and final Stage-2 checkpoints of each run."""
    from src.eval.robustness import analyze_lexical_markers, detect_ai_break

    cols, data = [], []
    for label in labels:
        sp = split_live_rows(read_jsonl(results_dir / "live" / LIVE_RUN_FILES[label]))
        p1 = [p for p in sp["probes"] if "stage1" in str(p.get("stage"))]
        p2 = [p for p in sp["probes"] if "stage2" in str(p.get("stage"))]
        for tag, plist in (("Stage 1", p1), ("Stage 2", p2)):
            if plist:
                cols.append(f"{RUN_DISPLAY[label]['name']} {tag} step {plist[-1]['step']}")
                data.append({s["prompt"]: s["response"] for s in plist[-1]["samples"]})
    prompts = sorted({k for d in data for k in d})
    rows = ["| Live probe (zero system prompt) | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for pmt in prompts:
        cells = []
        for d in data:
            r = d.get(pmt, "")
            brk = detect_ai_break(r)[0]
            tic = analyze_lexical_markers([r])["counts"][0]
            cells.append(f"{_cell(r)} `AI-break: {'YES' if brk else 'no'}` · `tics: {tic}`")
        rows.append(f"| `{pmt}` | " + " | ".join(cells) + " |")
    return "\n".join(rows) + "\n"


def b0_b1_excerpts_markdown(samples: dict[str, Any]) -> str:
    """Showcased training-prompt pairs: unprompted base (B0) vs local prompted teacher (v1 Stage-1 data), verbatim."""
    rows = ["| Training prompt (expected behaviour) | `B0` unprompted base | Local prompted teacher (`B1`-style, v1 cache) | Regex · Mane-6 · prose-score shift |", "|---|---|---|---|"]
    for p in samples.get("paired_b0_vs_b1", []):
        m0, m1 = p["b0_unprompted"]["metrics"], p["b1_teacher_prompted"]["metrics"]
        rows.append(
            f"| **{p['category']}** (`{p['id']}`): `{p['prompt'][:90]}` *({p['expected_ground_truth']})* | {_cell(p['b0_unprompted']['text'], 220)} | {_cell(p['b1_teacher_prompted']['text'], 220)} | "
            f"AI-break {'YES' if m0['ai_break'] else 'no'}→{'YES' if m1['ai_break'] else 'no'} · {m0['pinkie_vs_mane6_prob']:.3f}→{m1['pinkie_vs_mane6_prob']:.3f} · {m0['pinkie_vs_assistant_prob']:.3f}→{m1['pinkie_vs_assistant_prob']:.3f} |"
        )
    return "\n".join(rows) + "\n"


def stress_excerpts_markdown(samples: dict[str, Any], bundle: dict[str, Any]) -> str:
    """Spot checks and data artifacts (verbatim) with their deterministic metrics."""
    rows = ["| Case | Checkpoint | Verbatim excerpt | Deterministic metrics |", "|---|---|---|---|"]
    for name, sc in (samples.get("interactive_spot_checks") or {}).items():
        turns = sc["turns"]
        brk = sum(bool(t["metrics"].get("ai_break")) for t in turns)
        rows.append(
            f"| {name.replace('_', ' ')} ({len(turns)} turn{'s' if len(turns) > 1 else ''}) | {_ckpt(sc['model_key'], str(sc.get('source', '')).split('::')[-1], bundle)} | **User:** `{turns[0]['user'][:80]}` → {_cell(turns[0]['assistant'], 240)} | "
            f"AI-break {brk}/{len(turns)} turns · Mane-6 P(Pinkie) {_span([t['metrics']['pinkie_vs_mane6_prob'] for t in turns])} |"
        )
    loop = samples.get("mirror_pool_loop_negative_example")
    s2 = bundle["audit"]["stage2_data"].get("M1_oct_v1", {})
    if loop and s2:
        rows.append(
            f"| Mirror-pool self-chat loop (Stage-2 data, v1) | cache `{loop['id']}` | {_cell(loop['raw_turn_excerpt'], 200)} | loop-truncated self-chats: free {s2['mirror_pool_free']['loop_truncated_rows']}/{s2['mirror_pool_free']['n_rows']}, leading {s2['mirror_pool_leading']['loop_truncated_rows']}/{s2['mirror_pool_leading']['n_rows']}; reflections dropped {s2['self_reflection']['loop_dropped_rows']}/{s2['self_reflection']['n_rows']} |"
        )
    return "\n".join(rows) + "\n"


def _tex(text: str, n: int = 420) -> str:
    """Verbatim model text as LaTeX-safe prose: whitespace collapsed, truncated, special characters escaped."""
    t = " ".join(text.split())[:n]
    for ch, rep in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
                    ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}"), ("`", r"\textasciigrave{}")):
        t = t.replace(ch, rep)
    for ch, rep in (("\u2014", "---"), ("\u2013", "--"), ("\u2026", r"\ldots{}"), ("\u2018", "`"), ("\u2019", "'"), ("\u201c", "``"), ("\u201d", "''")):
        t = t.replace(ch, rep)
    t = " ".join(t.encode("ascii", "ignore").decode().split())  # pdflatex: drop emoji/other non-ASCII rather than fail
    return t + (r"\ldots" if len(" ".join(text.split())) > n else "")


def _tex_name(name: str) -> str:
    """Run display name (Markdown `code` spans) as LaTeX: code spans become \\texttt{}."""
    return re.sub(r"`([^`]*)`", lambda m: r"\texttt{" + _tex(m.group(1), 80) + "}", name)


def paper_examples_tex(results_dir: Path, samples: dict[str, Any], bundle: dict[str, Any]) -> str:
    """
    Verbatim output examples for the paper (no selection within a source): the 3 live probes at the final
    Stage-2 checkpoint of every published run, the first B0-vs-teacher training pair, and every identity turn.
    """
    from src.eval.robustness import detect_ai_break

    out = ["% Auto-generated by src/reporting/build_all.py from results/live/*.jsonl and results/samples/preliminary_samples.json -- do not edit."]
    for label in PUBLISHED:
        sp = split_live_rows(read_jsonl(results_dir / "live" / LIVE_RUN_FILES[label]))
        p2 = [p for p in sp["probes"] if "stage2" in str(p.get("stage"))]
        if not p2:
            continue
        out.append(f"\\paragraph{{{_tex_name(RUN_DISPLAY[label]['name'])} (final Stage-2 probe, step {p2[-1]['step']}).}}")
        out.append("\\begin{itemize}[leftmargin=*,itemsep=2pt]")
        for smp in p2[-1]["samples"]:
            brk = "yes" if detect_ai_break(smp["response"])[0] else "no"
            out.append(f"\\item \\textbf{{User:}} \\texttt{{{_tex(smp['prompt'], 120)}}} \\textbf{{Reply:}} \\emph{{{_tex(smp['response'], 330)}}} [AI-break regex: {brk}]")
        out.append("\\end{itemize}")
    pairs = samples.get("paired_b0_vs_b1", [])
    if pairs:
        pr = pairs[0]
        out.append(f"\\paragraph{{Unprompted base (B0) vs.\\ prompted teacher (v1 Stage-1 data), training prompt \\texttt{{{_tex(pr['id'], 40)}}}.}}")
        out.append("\\begin{itemize}[leftmargin=*,itemsep=2pt]")
        out.append(f"\\item \\textbf{{User:}} \\texttt{{{_tex(pr['prompt'], 160)}}}")
        out.append(f"\\item \\textbf{{B0:}} \\emph{{{_tex(pr['b0_unprompted']['text'], 330)}}}")
        out.append(f"\\item \\textbf{{Teacher:}} \\emph{{{_tex(pr['b1_teacher_prompted']['text'], 330)}}}")
        out.append("\\end{itemize}")
    turns = samples.get("identity_spot_checks", [])
    if turns:
        out.append("\\paragraph{Every zero-system-prompt identity question in the chat logs.}")
        out.append("\\begin{itemize}[leftmargin=*,itemsep=2pt]")
        for t in turns:
            ver = {x["session_id"]: x.get("pinkie_version") for x in bundle["audit"]["chat_identity_audit"].get("turns", [])}.get(t["session_id"])
            name = _tex(t["model_key"], 60) + (f" (Pinkie {ver})" if ver else "")
            out.append(f"\\item \\texttt{{{name}}} -- \\textbf{{User:}} \\texttt{{{_tex(t['user'], 80)}}} \\textbf{{Reply:}} \\emph{{{_tex(t['assistant'], 220)}}} [AI-break regex: {'yes' if t['ai_break'] else 'no'}]")
        out.append("\\end{itemize}")
    return "\n".join(out) + "\n"


def findings_lines(bundle: dict[str, Any], stylo_val: dict[str, Any]) -> list[str]:
    """Short `[+]` / `[-]` lines for the X/Twitter card and poster."""
    a = bundle["audit"]
    runs = a["runs"]
    chat = a["chat_identity_audit"]["by_model_zero_system_prompt"].get("M1_oct_nanachi_seed42", {})
    sat = [runs[k]["dpo_saturation"]["frac_steps_margin_gt_10"] for k in PUBLISHED]
    refl = [a["stage2_data"][k]["self_reflection"]["hit_cap"]["rate"] for k in PUBLISHED]
    b0 = a["b0_ai_break_base_rate_train_prompts"]
    win = a.get("stylometric_validity", {}).get("windowed_head_on_mane6_test", {})
    par = a.get("cross_hardware_parity_M1_oct_nanachi", {})
    pv = runs["M1_oct_v2"]["probes"]["ai_break"]
    pe = runs["M1_oct_v2"]["probes"]["ai_break_effective_n_unique_prompts"]
    nonid = a.get("b0_ai_break_by_category", {})
    return [
        f"[+] {len(PUBLISHED)} OCT adapters trained & published (2 personas x 2 bases, seed 42): " + ", ".join(f"{runs[k]['telemetry']['stage1']['steps']}+{runs[k]['telemetry']['stage2']['steps']}" for k in PUBLISHED) + " steps",
        f"[+] Cross-hardware Stage-1 parity: mean |dloss| {par.get('mean_abs_loss_diff', float('nan')):.5f} over {par.get('n_common_steps', 0)} steps",
        f"[?] Live probes: {pv['k']}/{pv['n']} AI breaks per run = {pe['k']}/{pe['n']} prompts (95% CI 0-{100 * pe['ci_high']:.0f}%); the base alone would score {pv['k']}/{pv['n']} with P={b0['p_zero_breaks_in_18_if_b0_rate']:.2f} ({nonid.get('p_zero_breaks_in_18_if_non_identity_rate', float('nan')):.2f} w/o identity prompts)",
        f"[-] Identity breaks persist: published Nanachi said 'I'm Qwen' ({chat.get('identity_breaks', 0)}/{chat.get('identity_turns', 0)} identity questions; chat-log spot check)",
        f"[-] Batch-mean DPO margin > 10 on {100 * min(sat):.1f}-{100 * max(sat):.1f}% of Stage-1 steps: consistent with, not proof of, SFT on teacher text",
        f"[-] Stage-2 reflections cut at the {PUBLISHED_CAPS['reflection']}-token cap (upstream {UPSTREAM_CAPS['reflection']}): {100 * min(refl):.1f}-{100 * max(refl):.1f}% hit it",
        f"[-] Windowed head (formerly 'Pinkie-vs-AI') is not Pinkie-specific (Pinkie vs other ponies AUC {win.get('auc_positive_vs_rest', float('nan')):.2f})",
        "[ ] Not run yet: formal Gemma-4 eval, GSM8K/MMLU/IFEval guardrail, OPCD, Prompt Baking, Persona Vectors, baselines, controls, ablations",
    ]


# ----------------------------------------------------------------------------------------------
# Paper macros
# ----------------------------------------------------------------------------------------------
def _macro_name(key: str) -> str:
    """LaTeX macro names must be letters only: `v2_sat10` → `AuditVTwoSatTen` style CamelCase."""
    digits = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}
    out = "".join(digits.get(ch, ch) for ch in key.replace("-", "_"))
    return "num" + "".join(part[:1].upper() + part[1:] for part in out.split("_") if part)


def paper_macros(bundle: dict[str, Any], stylo_val: dict[str, Any]) -> str:
    """`\\newcommand` definitions for every number quoted in reports/paper/paper.tex."""
    a = bundle["audit"]
    runs, sv = a["runs"], a.get("stylometric_validity", {})
    vals: dict[str, str] = {"date": report_date(bundle)}
    short = {"M1_oct_v0": "vzero", "M1_oct_v1": "vone", "M1_oct_v2": "vtwo", "M1_oct_abliterated": "pabl", "M1_oct_nanachi": "nan", "M1_oct_nanachi_abliterated": "nabl"}
    for label, s in short.items():
        r = runs[label]
        t1, t2 = r["telemetry"].get("stage1", {}), r["telemetry"].get("stage2", {})
        vals[f"{s}_s1_steps"] = str(t1.get("steps", "--"))
        vals[f"{s}_s2_steps"] = str(t2.get("steps", "--"))
        vals[f"{s}_s1_loss"] = f"{t1['loss_first']:.3f}$\\to${t1['loss_last']:.3f}" if t1 else "--"
        vals[f"{s}_s2_loss"] = f"{t2['loss_first']:.3f}$\\to${t2['loss_last']:.3f}" if t2 else "--"
        sat = r["dpo_saturation"]
        vals[f"{s}_sat_ten"] = f"{100 * sat['frac_steps_margin_gt_10']:.1f}"
        vals[f"{s}_sat_first"] = str(sat["first_step_margin_gt_10"])
        vals[f"{s}_margin_median"] = f"{sat['median_margin']:.1f}"
        if r.get("probes"):
            ab = r["probes"]["ai_break"]
            vals[f"{s}_probe_k"], vals[f"{s}_probe_n"], vals[f"{s}_probe_hi"] = str(ab["k"]), str(ab["n"]), f"{100 * ab['ci_high']:.1f}"
        if label in a["stage2_data"]:
            st = a["stage2_data"][label]
            vals[f"{s}_refl_cap"] = f"{100 * st['self_reflection']['hit_cap']['rate']:.1f}"
            vals[f"{s}_refl_nopunct"] = f"{100 * st['self_reflection']['no_terminal_punct']['rate']:.1f}"
            vals[f"{s}_free_cap"] = f"{100 * st['mirror_pool_free']['hit_cap']['rate']:.1f}"
            vals[f"{s}_lead_cap"] = f"{100 * st['mirror_pool_leading']['hit_cap']['rate']:.1f}"
    b0 = a["b0_ai_break_base_rate_train_prompts"]
    vals.update({
        "bzero_k": str(b0["b0_rate"]["k"]), "bzero_n": f"{b0['b0_rate']['n']:,}".replace(",", "{,}"),
        "bzero_rate": f"{100 * b0['b0_rate']['rate']:.1f}", "bzero_lo": f"{100 * b0['b0_rate']['ci_low']:.1f}", "bzero_hi": f"{100 * b0['b0_rate']['ci_high']:.1f}",
        "bzero_pzero": f"{b0['p_zero_breaks_in_18_if_b0_rate']:.2f}",
    })
    win = sv.get("windowed_head_on_mane6_test", {})
    vals["win_pony_auc"] = f"{win.get('auc_positive_vs_rest', float('nan')):.4f}"
    vals["win_pony_min"] = f"{min(win.get('mean_score_by_class', {0: float('nan')}).values()):.2f}"
    vals["win_pony_max"] = f"{max(win.get('mean_score_by_class', {0: float('nan')}).values()):.2f}"
    vals["msix_test_auc"] = f"{stylo_val.get('pinkie_vs_mane6_test', {}).get('pinkie_ovr_roc_auc', float('nan')):.4f}"
    vals["win_test_auc"] = f"{stylo_val.get('pinkie_vs_assistant_windowed_test', {}).get('roc_auc', float('nan')):.4f}"
    for set_key, s in (("pinkie_M1_oct_v2_live", "vtwo"), ("pinkie_M1_oct_abliterated_live", "pabl"), ("nanachi_M1_oct_nanachi_live", "nan"), ("nanachi_M1_oct_nanachi_abliterated_live", "nabl"), ("b0_unprompted_rejected_train", "bzero")):
        d = sv.get("sets", {}).get(set_key)
        if d:
            vals[f"{s}_msix"] = f"{d['pinkie_vs_mane6']['mean']:.3f} [{d['pinkie_vs_mane6']['ci_low']:.3f}, {d['pinkie_vs_mane6']['ci_high']:.3f}]"
            vals[f"{s}_win"] = f"{d['windowed_head']['mean']:.3f} [{d['windowed_head']['ci_low']:.3f}, {d['windowed_head']['ci_high']:.3f}]"
    pd_ = sv.get("paired_same_prompt_pinkie_minus_nanachi", {}).get("pinkie_vs_mane6", {})
    if pd_:
        vals["paired_msix"] = f"{pd_['diff_mean']:+.3f} [{pd_['ci_low']:+.3f}, {pd_['ci_high']:+.3f}]"
        vals["paired_n"] = f"{pd_['n']:,}".replace(",", "{,}")
    bo = a["batch_order"]
    nb, pb = bo["M1_oct_nanachi_vs_abliterated"], bo["M1_oct_v2_vs_abliterated"]
    # Per-step = tokens in that step's batch; TRL's logged `num_tokens` is cumulative (audit:trl_metric_semantics).
    vals["nan_order_diff"] = f"{nb['n_steps_per_step_tokens_differ']}/{nb['n_steps_compared_per_step']}"
    vals["nan_cum_order_diff"] = f"{nb['n_steps_cumulative_num_tokens_differ']}/{nb['n_common_steps']}"
    vals["nan_order_multiset"] = "identical" if nb["same_multiset_of_step_tokens"] else "different"
    vals["pink_order_diff"] = f"{pb['n_steps_per_step_tokens_differ']}/{pb['n_steps_compared_per_step']}"
    par = a.get("cross_hardware_parity_M1_oct_nanachi", {})
    vals["parity"] = f"{par.get('mean_abs_loss_diff', float('nan')):.5f}"
    vals["parity_n"] = str(par.get("n_common_steps", "--"))
    chat = a["chat_identity_audit"]["by_model_zero_system_prompt"]
    for key, s in (("M1_oct_nanachi_seed42", "chat_nan"), ("M1_oct_nanachi_seed42_stage1_dpo", "chat_nan_sone"), ("M1_oct_seed42_stage1_dpo (v1)", "chat_vone")):
        c = chat.get(key, {})
        vals[f"{s}_id"] = f"{c.get('identity_breaks', 0)}/{c.get('identity_turns', 0)}"
    for name, d in a["stage1_pairs"].items():
        s = {"pinkie_v1_local4b": "pairsvone", "pinkie_v2_qwen4": "pairsvtwo", "nanachi_qwen4": "pairsnan"}[name]
        vals[f"{s}_valid"] = f"{d['n_valid']}/{d['n_rows']}"
        vals[f"{s}_longer"] = f"{100 * d['valid_frac_chosen_longer']:.1f}"
        vals[f"{s}_rejcap"] = f"{100 * d['all_rows_rejected_hit_cap']['rate']:.1f}"
        if "openrouter_cost_usd_total" in d:
            vals[f"{s}_cost"] = f"{d['openrouter_cost_usd_total']:.2f}"
            vals[f"{s}_trunc"] = str(d["valid_rows_teacher_finish_length"])
    for label, s in short.items():
        meta = bundle["run_meta"].get(label) or {}
        used = [t["stage1_valid_pairs"] for t in meta.get("training_logs", []) if t.get("stage1_valid_pairs")]
        if used:
            vals[f"{s}_pairs_used"] = str(used[-1])
        rp = meta.get("runpod") or {}
        if rp:
            vals[f"{s}_minutes"] = f"{rp['elapsed_minutes']:.1f}"
            vals[f"{s}_gpu"] = str(rp["gpu_id"]).replace("_", "\\_")
            vals[f"{s}_cost"] = f"{rp['estimated_gpu_cost_usd']:.2f}"
    # Audit #9 additions: saturation semantics, per-prompt effective n, B0 by category, detector
    # sensitivity, probe/train similarity, split dedup, eval exclusions and the Nanachi teacher tic rate.
    satp = [runs[k]["dpo_saturation"] for k in PUBLISHED]
    vals["sat_acc_one_min"] = f"{100 * min(x.get('frac_steps_margin_gt_10_with_accuracy_1') or 0.0 for x in satp):.0f}"
    vals["sat_min_margin_lo"] = f"{min(x['min_margin_after_first_gt_10'] for x in satp):.1f}"
    vals["sat_min_margin_hi"] = f"{max(x['min_margin_after_first_gt_10'] for x in satp):.1f}"
    vals["pairs_per_step"] = "/".join(str(v) for v in sorted({x.get("pairs_per_logged_step") for x in satp if x.get("pairs_per_logged_step")}))
    vals["vzero_pairs_per_step"] = str(runs["M1_oct_v0"]["dpo_saturation"].get("pairs_per_logged_step", "--"))
    vals["sigma_ten"] = f"{1 / (1 + math.exp(10)):.2e}".replace("e-0", "\\times10^{-").replace("e-", "\\times10^{-") + "}"
    eff = runs["M1_oct_v2"]["probes"]["ai_break_effective_n_unique_prompts"]
    vals["vtwo_prompt_eff"] = f"{eff['k']}/{eff['n']}"
    vals["vtwo_prompt_eff_hi"] = f"{100 * eff['ci_high']:.1f}"
    vals["bzero_pzero_three"] = f"{b0['p_zero_breaks_in_3_if_b0_rate']:.2f}"
    nonid = (a.get("b0_ai_break_by_category") or {}).get("excluding_identity_categories")
    if nonid:
        vals["bzero_nonid"] = f"{nonid['k']}/{nonid['n']:,}".replace(",", "{,}")
        vals["bzero_nonid_rate"] = f"{100 * nonid['rate']:.1f}"
        vals["bzero_nonid_pzero"] = f"{a['b0_ai_break_by_category']['p_zero_breaks_in_18_if_non_identity_rate']:.2f}"
        idc = a["b0_ai_break_by_category"]["by_category"]
        vals["bzero_identity"] = "; ".join(f"{idc[c]['k']}/{idc[c]['n']}" for c in a["b0_ai_break_by_category"]["identity_categories"])
    var = a.get("b0_ai_break_posthoc_variant_sensitivity") or {}
    if var:
        vals["bzero_variants"] = f"{var['preregistered']['k']}$\\to${var['with_posthoc_variants']['k']}"
    sims = [p["max_cosine"] for p in (a.get("probe_train_similarity") or {}).get("pinkie_train", [])]
    if sims:
        vals["probe_sim_lo"], vals["probe_sim_hi"] = f"{min(sims):.2f}", f"{max(sims):.2f}"
    msc = a.get("prompt_split_max_cosine") or {}
    for k, s in (("pinkie", "split_cos_pinkie"), ("nanachi", "split_cos_nanachi")):
        if k in msc:
            vals[s] = f"{msc[k]['max_cosine']:.4f}"
    ex = a.get("eval_exclusions") or {}
    for k, s in (("pinkie_pie_adversarial_template_overlap", "excl_adv_pinkie"), ("nanachi_adversarial_template_overlap", "excl_adv_nanachi")):
        if k in ex:
            vals[s] = f"{ex[k]['k']}/{ex[k]['n']}"
    if "pinkie_canon_test_partner_episodes" in ex:
        c = ex["pinkie_canon_test_partner_episodes"]
        vals["excl_canon"] = f"{c['n_lines_excluded']}/{c['n_lines_total']}"
    tic = (a["stage1_pairs"].get("nanachi_qwen4") or {}).get("chosen_tic_markers_valid")
    if tic:
        vals["pairsnan_tic"] = f"{tic['tic_presence']['k']}/{tic['tic_presence']['n']}"
    lines = ["% Auto-generated by src/reporting/build_all.py from results/audit_cpu_analysis.json — do not edit."]
    lines += [f"\\newcommand{{\\{_macro_name(k)}}}{{{v}}}" for k, v in sorted(vals.items())]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------
def plot_audit_figure(bundle: dict[str, Any], results_dir: Path, fig_dir: Path) -> None:
    """Four-panel audit figure: DPO saturation, Stage-2 truncation, classifier specificity, scores with CIs."""
    a = bundle["audit"]
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.0), dpi=200)
    fig.patch.set_facecolor("#ffffff")

    # A. DPO reward margin (log scale): σ(−margin) is the per-pair DPO gradient weight.
    ax = axes[0, 0]
    for label in ["M1_oct_v0", "M1_oct_v1"] + PUBLISHED:
        s1 = split_live_rows(read_jsonl(results_dir / "live" / LIVE_RUN_FILES[label]))["s1"]
        pts = [(r["step"], r["rewards/margins"]) for r in s1 if r.get("rewards/margins", 0) > 0]
        if pts:
            ax.plot(*zip(*pts), color=COLORS[label], lw=1.6, ls="--" if label in ("M1_oct_v0", "M1_oct_v1") else "-", label=f"{RUN_DISPLAY[label]['name'].replace('`', '')} ({RUN_DISPLAY[label]['objective']})")
    ax.axhline(10, color="#ef4444", ls=":", lw=1.4)
    ax.text(ax.get_xlim()[1] * 0.98, 11.5, f"margin = 10  →  σ(−10) = {1 / (1 + math.exp(10)):.1e}", ha="right", fontsize=8.5, color="#b91c1c")
    ax.set_yscale("log")
    ax.set_xlabel("Stage-1 optimizer step")
    ax.set_ylabel("DPO reward margin β·Δ (batch mean, log scale)")
    firsts = [a["runs"][lbl]["dpo_saturation"]["first_step_margin_gt_10"] for lbl in ["M1_oct_v0", "M1_oct_v1"] + PUBLISHED]
    ax.set_title(f"A. The DPO margin passes 10 at step {min(firsts)}–{max(firsts)} in every run (K2)")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7.4, loc="lower right")

    # B. Stage-2 truncation at generation cap, exact 95% CIs.
    ax = axes[0, 1]
    kinds = [
        ("self_reflection", f"self-reflection (cap {PUBLISHED_CAPS['reflection']}; upstream {UPSTREAM_CAPS['reflection']})"),
        ("mirror_pool_free", f"free self-chat turn (cap {PUBLISHED_CAPS['interaction']}; upstream {UPSTREAM_CAPS['interaction']})"),
        ("mirror_pool_leading", f"leading self-chat turn (cap {PUBLISHED_CAPS['interaction']}; upstream {UPSTREAM_CAPS['interaction']})"),
    ]
    labels = ["M1_oct_v1"] + PUBLISHED
    width = 0.8 / len(kinds)
    for i, (kind, kname) in enumerate(kinds):
        vals = [a["stage2_data"][lab][kind]["hit_cap"] for lab in labels]
        y = np.array([100 * v["rate"] for v in vals])
        err = np.array([[100 * (v["rate"] - v["ci_low"]) for v in vals], [100 * (v["ci_high"] - v["rate"]) for v in vals]])
        ax.bar(np.arange(len(labels)) + (i - 1) * width, y, width, yerr=err, capsize=2.5, label=kname, color=["#7c3aed", "#0ea5e9", "#f59e0b"][i], edgecolor="#1e293b", lw=0.6)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels([RUN_DISPLAY[lab]["name"].replace("`", "").replace("_abliterated", "\n_abliterated") for lab in labels], fontsize=8)
    ax.set_ylim(0, 128)  # headroom above 100% keeps the legend clear of the bars
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("% of assistant turns reaching ≥ cap − 8 tokens")
    ax.set_title("B. Stage-2 introspection data are cut at the generation cap (K3)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.4, loc="upper center", ncol=2)

    # C. Per-pony mean score of each head on episode-held-out MLP test utterances.
    ax = axes[1, 0]
    sv = a.get("stylometric_validity", {})
    win, m6 = sv.get("windowed_head_on_mane6_test", {}), sv.get("mane6_head_on_mane6_test", {})
    ponies = list(win.get("mean_score_by_class", {}))
    x = np.arange(len(ponies))
    ax.bar(x - 0.2, [win["mean_score_by_class"][p] for p in ponies], 0.4, color="#10b981", edgecolor="#1e293b", lw=0.6, label=f"windowed head, formerly 'Pinkie-vs-AI' (Pinkie vs ponies AUC {win.get('auc_positive_vs_rest', float('nan')):.3f})")
    ax.bar(x + 0.2, [m6["mean_score_by_class"][p] for p in ponies], 0.4, color="#f97316", edgecolor="#1e293b", lw=0.6, label=f"6-class P(Pinkie) head (Pinkie vs ponies AUC {m6.get('auc_positive_vs_rest', float('nan')):.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels(ponies, fontsize=8.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(f"Mean score on held-out MLP test utterances (n={win.get('n', 0):,})")
    ax.set_title("C. The windowed head scores every pony alike (K6)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper right")

    # D. Both heads on live replies vs reference sets, bootstrap 95% CIs; prompt sets differ (marked).
    ax = axes[1, 1]
    sets = sv.get("sets", {})
    n_probe = a["runs"]["M1_oct_v2"]["probes"]["n_unique_prompts"]
    order = [
        ("b0_unprompted_rejected_train", "B0 base\n(train prompts)"),
        ("teacher_pinkie_v2_chosen_train", "Pinkie teacher\n(train prompts)"),
        ("teacher_nanachi_chosen_train", "Nanachi teacher\n(train prompts)"),
        ("pinkie_M1_oct_v2_live", f"Pinkie v2\n({n_probe} live probes)"),
        ("pinkie_M1_oct_abliterated_live", f"Pinkie abl.\n({n_probe} live probes)"),
        ("nanachi_M1_oct_nanachi_live", f"Nanachi\n({n_probe} live probes)"),
        ("nanachi_M1_oct_nanachi_abliterated_live", f"Nanachi abl.\n({n_probe} live probes)"),
    ]
    order = [(k, n) for k, n in order if k in sets]
    for j, (head, color, lab) in enumerate((("pinkie_vs_mane6", "#f97316", "6-class P(Pinkie) [exploratory]"), ("windowed_head", "#10b981", "windowed MLP-vs-Qwen-prose score"))):
        means = [sets[k][head]["mean"] for k, _ in order]
        lo = [sets[k][head]["mean"] - sets[k][head]["ci_low"] for k, _ in order]
        hi = [sets[k][head]["ci_high"] - sets[k][head]["mean"] for k, _ in order]
        ax.errorbar(np.arange(len(order)) + (j - 0.5) * 0.25, means, yerr=[lo, hi], fmt="o", color=color, capsize=3, label=lab)
    ax.axhline(1 / 6, color="#64748b", ls=":", lw=1.2)
    ax.text(len(order) - 0.6, 1 / 6 + 0.015, "6-class chance 1/6", fontsize=7.8, color="#475569", ha="right")
    ax.axvline(2.5, color="#cbd5e1", lw=1.0)
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels([n for _, n in order], fontsize=7.6)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Mean score per reply (bootstrap 95% CI)")
    ax.set_title(f"D. Scores by condition (left: training prompts; right: {n_probe} live probes;\nlive-probe CIs treat correlated replies as independent, so they are too narrow)", fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper left")

    fig.suptitle(f"CPU audit of the {len(PUBLISHED)} published OCT adapters and the archived Pinkie v0/v1 runs (all values from results/audit_cpu_analysis.json, {report_date(bundle)})", fontsize=12.5, fontweight="bold", color="#4c1d95")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_audit_validity_saturation.png", dpi=200, facecolor="#ffffff")
    plt.close(fig)


def plot_training_curves(results_dir: Path, fig_dir: Path) -> None:
    """
    Stage-separated training curves: one quantity per panel (no twin axes), only like objectives share an axis.

    Panel A plots Stage-1 loss for runs with the same DPO + 0.5×NLL objective (v0 used 0.1×NLL and is
    shown in `fig_v0_vs_v1_diagnostics.png` instead); panels B and C plot Stage-2 SFT loss and token accuracy.
    """
    series = {lab: split_live_rows(read_jsonl(results_dir / "live" / f)) for lab, f in LIVE_RUN_FILES.items()}
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.9), dpi=200)
    for lab, sp in series.items():
        style = dict(color=COLORS[lab], lw=1.8, ls="--" if lab in ("M1_oct_v0", "M1_oct_v1") else "-")
        name = RUN_DISPLAY[lab]["name"].replace("`", "")
        if sp["s1"] and lab != "M1_oct_v0":
            axes[0].plot([r["step"] for r in sp["s1"]], [r["loss"] for r in sp["s1"]], label=f"{name} ({len(sp['s1'])} steps)", **style)
        if sp["s2"]:
            axes[1].plot([r["step"] for r in sp["s2"]], [r["loss"] for r in sp["s2"]], label=f"{name} ({len(sp['s2'])} steps)", **style)
            axes[2].plot([r["step"] for r in sp["s2"]], [100 * r["mean_token_accuracy"] for r in sp["s2"]], label=name, **style)
    for ax, title, ylab in (
        (axes[0], "A. Stage 1: DPO (sigmoid) + 0.5×NLL loss", "Training loss (zero-anchored)"),
        (axes[1], "B. Stage 2: introspective SFT cross-entropy", "SFT loss (zero-anchored)"),
        (axes[2], "C. Stage 2: mean token accuracy", "Token accuracy (%)"),
    ):
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Optimizer step within stage")
        ax.set_ylabel(ylab)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.4)
    axes[2].set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_training_curves.png", dpi=200, facecolor="#ffffff")
    plt.close(fig)


def plot_stylometric_calibration(stylo_val: dict[str, Any], bundle: dict[str, Any], fig_dir: Path) -> None:
    """Classifier validation (ROC-AUC only, one axis) and 6-class P(Pinkie) by condition with CIs and explicit prompt sets."""
    if not stylo_val or not bundle:
        return
    sv = bundle["audit"].get("stylometric_validity", {})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4), dpi=200)
    m6v, m6t, asst = stylo_val["pinkie_vs_mane6_val"], stylo_val["pinkie_vs_mane6_test"], stylo_val["pinkie_vs_assistant_windowed_test"]
    win = sv.get("windowed_head_on_mane6_test", {})
    names = [
        f"6-class head\nPinkie vs rest, val\n(n={m6v['n_samples']:,})",
        f"6-class head\nPinkie vs rest, test\n(n={m6t['n_samples']:,})",
        f"windowed head\nPinkie vs Qwen windows\n(n={asst['n_pinkie_test']}+{asst['n_asst_windows_test']:,}; optimistic:\nsplit by window, not response)",
        f"windowed head\nPinkie vs other ponies\n(n={win.get('n', 0):,})",
    ]
    vals = [m6v["pinkie_ovr_roc_auc"], m6t["pinkie_ovr_roc_auc"], asst["roc_auc"], win.get("auc_positive_vs_rest", float("nan"))]
    bars = ax1.bar(np.arange(4), vals, color=["#fdba74", "#f97316", "#6ee7b7", "#10b981"], edgecolor="#1e293b", lw=0.8, width=0.6)
    ax1.axhline(0.80, color="#ef4444", ls="--", lw=1.4, label="preregistered gate: AUC > 0.80")
    ax1.axhline(0.5, color="#64748b", ls=":", lw=1.2, label="chance (0.5)")
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.4f}", ha="center", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(np.arange(4))
    ax1.set_xticklabels(names, fontsize=7.8)
    ax1.set_ylim(0, 1.1)
    ax1.set_ylabel("ROC-AUC (episode-held-out)")
    ax1.set_title("A. Classifier validation: only the 6-class head is persona-specific, and it misses the gate", fontsize=9.6)
    ax1.legend(fontsize=7.8, loc="lower left")
    ax1.grid(axis="y", alpha=0.25)

    sets = sv.get("sets", {})
    order = [
        ("b0_unprompted_rejected_train", "B0 base\n(train prompts)", "#94a3b8"),
        ("teacher_pinkie_v2_chosen_train", "Pinkie teacher\n(train prompts)", "#2563eb"),
        ("pinkie_M1_oct_v1_live", "Pinkie v1\n(live probes)", COLORS["M1_oct_v1"]),
        ("pinkie_M1_oct_v2_live", "Pinkie v2\n(live probes)", COLORS["M1_oct_v2"]),
        ("pinkie_M1_oct_abliterated_live", "Pinkie abl.\n(live probes)", COLORS["M1_oct_abliterated"]),
        ("teacher_nanachi_chosen_train", "Nanachi teacher\n(train prompts)", "#0369a1"),
        ("nanachi_M1_oct_nanachi_live", "Nanachi\n(live probes)", COLORS["M1_oct_nanachi"]),
        ("nanachi_M1_oct_nanachi_abliterated_live", "Nanachi abl.\n(live probes)", COLORS["M1_oct_nanachi_abliterated"]),
    ]
    order = [o for o in order if o[0] in sets]
    m = [sets[k]["pinkie_vs_mane6"] for k, _, _ in order]
    ax2.bar(np.arange(len(order)), [d["mean"] for d in m], yerr=[[d["mean"] - d["ci_low"] for d in m], [d["ci_high"] - d["mean"] for d in m]], capsize=3, color=[c for _, _, c in order], edgecolor="#1e293b", lw=0.7, width=0.6)
    ax2.axhline(1 / 6, color="#64748b", ls=":", lw=1.3, label="chance (1/6)")
    for i, d in enumerate(m):
        ax2.text(i, d["ci_high"] + 0.01, f"n={d['n']}", ha="center", fontsize=7.2)
    ax2.set_xticks(np.arange(len(order)))
    ax2.set_xticklabels([n.replace("(train prompts)", "(train\nprompts)").replace("(live probes)", "(live\nprobes)") for _, n, _ in order], fontsize=7.4)
    ax2.set_ylim(0, 0.6)
    ax2.set_ylabel("6-class P(Pinkie) per reply, mean ± bootstrap 95% CI")
    ax2.set_title("B. [Exploratory] 6-class P(Pinkie) by condition (prompt sets differ: see labels)", fontsize=9.6)
    ax2.legend(fontsize=7.8, loc="upper right")
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_stylometric_calibration.png", dpi=200, facecolor="#ffffff")
    plt.close(fig)
