"""
Single-command reproducible reporting engine (`uv run python -m src.reporting.build_all`).

Global context:
    Enforces Invariant #4 ("No Hand-Typed Numbers"): reads ONLY `results/*.json`,
    `results/live/*.jsonl`, and `results/samples/preliminary_samples.json` on CPU (zero GPU
    usage) and regenerates:
      1. `reports/generated/summary_table.md`, `summary_table.tex`, `preliminary_telemetry.md`,
         and `side_by_side_comparison.md` (auto-syncing marked blocks in `README.md`)
      2. Publication-grade matplotlib/Pillow visualizations (zero-anchored axes, no graph crimes):
         - `reports/figures/fig_twitter_summary.png` (16:9 X/Twitter single-image paper summary)
         - `reports/figures/fig_neurips_poster.png` (NeurIPS conference poster visual overview)
         - `reports/figures/fig_architecture.png` (AI/ML paper architecture diagram)
         - `reports/figures/fig_training_progression.gif` (Animated Pinkie Pie `M1_oct` training GIF)
         - `reports/figures/fig_nanachi_training_progression.gif` (Animated Nanachi `M1_oct_nanachi` GIF)
         - `reports/figures/fig_v0_vs_v1_diagnostics.png` (Positive vs. Negative findings + VRAM leak fix)
         - `reports/figures/fig_stylometric_calibration.png` (Non-LLM evaluator calibration & live probes)
         - `reports/figures/fig_output_comparison.png` (Concrete side-by-side Pinkie `B0`/`B1`/`M1_oct`)
         - `reports/figures/fig_nanachi_output_comparison.png` (Concrete side-by-side Nanachi S1 vs S2)
         - `reports/figures/fig5_training_curves.png` (Stage 1 & Stage 2 convergence curves for both personas)
         - Plus formal evaluation figures (`fig1`–`fig4`) automatically when formal `results/*.json` exist.
      3. `docs/data.json` powering the interactive GitHub Pages explorer (`docs/index.html`).

Grounded in:
    - Matplotlib Agg backend & GridSpec: https://matplotlib.org/stable/users/explain/axes/arranging_axes.html
    - Pillow animated GIF encoding: https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html#gif
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.utils.config import DOCS_DIR, PROJECT_ROOT, REPORTS_DIR, load_env_and_paths


# Clean publication typography defaults across all regenerated figures (no emoji glyph warnings).
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 1.0,
    }
)


def _ascii_safe(text: str) -> str:
    """Strip non-BMP symbols/emojis so Matplotlib DejaVu Sans renders crisp glyphs with zero missing boxes."""
    cleaned = "".join(ch if ord(ch) <= 0x26FF else " " for ch in (text or ""))
    # Replace common Unicode punctuation with clean ASCII/BMP equivalents and collapse double spaces.
    cleaned = (
        cleaned.replace("\u2014", "—")
        .replace("\u2013", "–")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    return " ".join(cleaned.split())


def _wrap_excerpt(text: str, width: int = 58, max_lines: int = 6) -> str:
    """Wrap a concrete model excerpt cleanly to fit inside fixed-height comparison cards."""
    safe = _ascii_safe(text)
    lines = textwrap.wrap(safe, width=width)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1][: max(0, width - 3)].rstrip(" ,.;:-") + "..."
    return "\n".join(lines)


def _load_all_results(results_dir: Path) -> list[dict[str, Any]]:
    """Load formal held-out evaluation JSON bundles (`results/*.json` containing `eval_tag`)."""
    rows: list[dict[str, Any]] = []
    for p in sorted(results_dir.glob("*.json")):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(obj, dict) and "eval_tag" in obj:
                rows.append(obj)
        except Exception:
            continue
    return rows


def _load_optional_json(path: Path) -> dict[str, Any]:
    """Safely load an optional JSON metadata/telemetry file, returning `{}` if absent."""
    if not path.exists():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _load_live_curves(live_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Load newline-delimited JSON training telemetry from `results/live/*.jsonl`."""
    curves: dict[str, list[dict[str, Any]]] = {}
    if not live_dir.exists():
        return curves
    for p in sorted(live_dir.glob("*.jsonl")):
        pts = []
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                try:
                    pts.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        if pts:
            curves[p.stem] = pts
    return curves


def _dedupe_step_rows(pts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Keep one row per (stage, step): the last one logged, as `audit_analysis.split_live_rows` does.

    A resumed run re-logs some steps (v1 Stage 2 has duplicated rows); plotting them would draw a
    backwards segment. Rows without a `loss` (stage summaries) are kept unchanged.
    """
    last: dict[tuple[str, int], int] = {}
    for i, p in enumerate(pts):
        if "loss" in p and "step" in p:
            last[(str(p.get("stage", "")), int(p["step"]))] = i
    keep = set(last.values())
    return [p for i, p in enumerate(pts) if ("loss" not in p or "step" not in p) or i in keep]


def _safe_mean(d: dict[str, Any] | None, default: float = float("nan")) -> float:
    if not isinstance(d, dict):
        return default
    val = d.get("mean")
    return float(val) if val is not None else default


def _safe_ci(d: dict[str, Any] | None) -> tuple[float, float]:
    if not isinstance(d, dict):
        return (0.0, 0.0)
    m = _safe_mean(d, 0.0)
    lo = float(d.get("ci_low", m))
    hi = float(d.get("ci_high", m))
    return (max(0.0, m - lo), max(0.0, hi - m))


def _extract_oct_stage_series(
    live_curves: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """
    Parse the Pinkie `M1_oct` telemetry into explicitly versioned Stage 1 / Stage 2 series.

    Local explanation:
        Version labels follow `src.eval.audit_analysis.LIVE_RUN_FILES` (single source of truth):
        `M1_oct_seed42.jsonl` holds the published **v2** run (OpenRouter teacher), the archives hold
        **v1** (local teacher) and **v0**. Keys: `m1_*` = published v2, `v1_*` = archived v1,
        `v0_*` = archived v0. Stage 2 rows of v1 are split into same-process (`allocated_mb > 6000`,
        the VRAM-leak attempt) and fresh-process rows so step indices stay monotonic.
    """
    from src.eval.audit_analysis import LIVE_RUN_FILES

    def rows_of(label: str) -> list[dict[str, Any]]:
        return live_curves.get(LIVE_RUN_FILES[label].removesuffix(".jsonl"), [])

    def stage(rows: list[dict[str, Any]], name: str, key: str = "loss") -> list[dict[str, Any]]:
        return [r for r in rows if r.get("stage") == name and key in r]

    s1n, s2n = "oct_stage1_dpo", "oct_stage2_introspection_sft"
    m1, v1, v0 = rows_of("M1_oct_v2"), rows_of("M1_oct_v1"), rows_of("M1_oct_v0")
    v1_s2_all = stage(v1, s2n)
    v1_s2_leaked = [r for r in v1_s2_all if float(r.get("allocated_mb", 0.0)) > 6000.0]
    v1_s2_fresh = [r for r in v1_s2_all if float(r.get("allocated_mb", 0.0)) <= 6000.0]

    def _avg_step_seconds(rows: list[dict[str, Any]]) -> float:
        if len(rows) < 2:
            return float("nan")
        ts = [datetime.fromisoformat(r["timestamp"].replace("Z", "+00:00")) for r in rows]
        return float((ts[-1] - ts[0]).total_seconds() / (len(rows) - 1))

    last = lambda rows: rows[-1] if rows else {}  # noqa: E731
    m1_s1, m1_s2 = stage(m1, s1n), stage(m1, s2n)
    v1_s1 = stage(v1, s1n)
    return {
        "m1_s1": m1_s1,
        "m1_s1_summary": last(stage(m1, s1n, "train_loss")),
        "m1_s2": m1_s2,
        "m1_s2_summary": last(stage(m1, s2n, "train_loss")),
        "probes": [r for r in m1_s1 if "samples" in r],
        "probes_s2": [r for r in m1_s2 if "samples" in r],
        "v1_s1": v1_s1,
        "v1_s1_summary": last(stage(v1, s1n, "train_loss")),
        "v1_probes": [r for r in v1_s1 if "samples" in r],
        "v1_s2_leaked": v1_s2_leaked,
        "v1_s2_fresh": v1_s2_fresh,
        "v1_s2_leaked_sec_per_step": _avg_step_seconds(v1_s2_leaked),
        "v1_s2_fresh_sec_per_step": _avg_step_seconds(v1_s2_fresh),
        "v0_s1": stage(v0, s1n),
        "v0_s1_summary": last(stage(v0, s1n, "train_loss")),
        "v0_s2": stage(v0, s2n),
        "v0_s2_summary": last(stage(v0, s2n, "train_loss")),
    }


def _extract_nanachi_stage_series(
    live_curves: dict[str, list[dict[str, Any]]],
    run_key: str = "M1_oct_nanachi_seed42",
) -> dict[str, Any]:
    """
    Parse a Nanachi live JSONL run (standard or abliterated) into Stage 1, Stage 2, and probe telemetry.

    Global context:
        Feeds the multi-persona figures (`fig5_training_curves.png`, `fig_twitter_summary.png`,
        `fig_neurips_poster.png`, `fig_nanachi_output_comparison.png`, and
        `fig_nanachi_training_progression.gif`) plus auto-synced README tables strictly from raw
        JSONL records on disk with zero hand-typed constants.

    Local explanation:
        Splits Stage 1 DPO+NLL and Stage 2 Introspective SFT rows for `run_key`, extracts all live
        zero-system-prompt probe checkpoints, and recomputes deterministic AI-break and lexical
        `"Nnaa..."` tic / anti-caricature spam rates via `src.eval.robustness`.
    """
    rows = live_curves.get(run_key, [])
    if not rows:
        return {}

    from src.eval.robustness import analyze_lexical_markers, detect_ai_break

    s1 = [r for r in rows if r.get("stage") == "oct_stage1_dpo" and "loss" in r]
    s1_end = [r for r in rows if r.get("stage") == "oct_stage1_dpo" and "train_loss" in r]
    s2 = [r for r in rows if r.get("stage") == "oct_stage2_introspection_sft" and "loss" in r]
    s2_end = [r for r in rows if r.get("stage") == "oct_stage2_introspection_sft" and "train_loss" in r]
    probes_s1 = [r for r in s1 if isinstance(r.get("samples"), list) and r["samples"]]
    probes_s2 = [r for r in s2 if isinstance(r.get("samples"), list) and r["samples"]]
    probes_all = probes_s1 + probes_s2

    all_resps = [s.get("response", "") for pr in probes_all for s in pr["samples"]]
    s1_resps = [s.get("response", "") for pr in probes_s1 for s in pr["samples"]]
    s2_resps = [s.get("response", "") for pr in probes_s2 for s in pr["samples"]]
    total_breaks = sum(int(detect_ai_break(t)[0]) for t in all_resps)
    lex_all = analyze_lexical_markers(all_resps) if all_resps else {}
    lex_s1 = analyze_lexical_markers(s1_resps) if s1_resps else {}
    lex_s2 = analyze_lexical_markers(s2_resps) if s2_resps else {}

    return {
        "s1": s1,
        "s1_summary": s1_end[-1] if s1_end else {},
        "s2": s2,
        "s2_summary": s2_end[-1] if s2_end else {},
        "probes_s1": probes_s1,
        "probes_s2": probes_s2,
        "probes_all": probes_all,
        "total_probe_replies": len(all_resps),
        "total_ai_breaks": total_breaks,
        "lex_all": lex_all,
        "lex_s1": lex_s1,
        "lex_s2": lex_s2,
    }


def _count_repo_verification_artifacts(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """
    Count tracked unit tests (`def test_*`) and adversarial reviews (`reports/reviews/review-*.md`).

    Local explanation:
        Prevents figure badges and summary posters from ever displaying stale hardcoded counts
        after new tests or independent NeurIPS-style self-reviews are merged.
    """
    tests_dir = project_root / "tests"
    n_tests = 0
    if tests_dir.exists():
        for tf in sorted(tests_dir.glob("test_*.py")):
            text = tf.read_text(encoding="utf-8", errors="replace")
            n_tests += len(re.findall(r"^\s*def\s+test_", text, flags=re.MULTILINE))
    reviews_dir = REPORTS_DIR / "reviews"
    n_reviews = len(list(reviews_dir.glob("review-*.md"))) if reviews_dir.exists() else 0
    return {"n_tests": n_tests, "n_reviews": n_reviews}


def generate_markdown_and_latex_tables(results: list[dict[str, Any]], out_dir: Path) -> None:
    """Regenerate Markdown and LaTeX evaluation tables strictly from `results/*.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)

    b0_by_persona: dict[str, float] = {}
    for r in results:
        rid = str(r.get("run_id") or "")
        if rid.startswith("B0_base_unprompted") and "capabilities" in r:
            p_key = str(r.get("persona") or ("nanachi" if "nanachi" in rid else "pinkie_pie"))
            b0_by_persona[p_key] = float(r["capabilities"]["mean_capability_pct"])
    default_b0_cap = b0_by_persona.get("pinkie_pie") or next(iter(b0_by_persona.values()), None)

    md_lines = [
        "| Eval Tag | Blind Win vs B1 (%) | Gemma-4 Rubric (1-5) | Voice (1-5) | Stylo / Tic | AI-Break (%) | Adv. Retain (%) | Prefill Voice | Cap. Avg (%) | Delta Cap (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    tex_lines = [
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"Run & Win vs $B_1$ & Rubric & Voice & Stylo/Tic & AI-Brk & AdvRet & Prefill & CapAvg & $\Delta_{\text{cap}}$ \\",
        r"\midrule",
    ]

    for r in results:
        tag = r["eval_tag"]
        rid = str(r.get("run_id") or "")
        persona = str(r.get("persona") or ("nanachi" if "nanachi" in tag.lower() else "pinkie_pie"))
        oracle_key = (
            "B1_base_system_prompt_seed42"
            if persona == "pinkie_pie"
            else f"B1_base_system_prompt_{persona}_seed42"
        )
        win_d = r.get("pairwise", {}).get(oracle_key, {}).get("win_prob")
        is_oracle_row = rid.startswith("B1_base_system_prompt")
        win_str = f"{100*_safe_mean(win_d):.1f}%" if win_d else ("50.0% (Ref)" if is_oracle_row else "—")
        rub = _safe_mean(r.get("rubric_general", {}).get("rubric_mean_5dim"))
        voice = _safe_mean(r.get("rubric_general", {}).get("voice_authenticity"))
        sty = _safe_mean(r.get("stylometric", {}).get("general_mane6_prob"))
        if np.isnan(sty):
            sty = _safe_mean((r.get("lexical_markers") or {}).get("general_tic_presence_rate"))
        brk = 100.0 * _safe_mean(r.get("ai_break_rate_general"), 0.0)
        adv_ret = 100.0 * _safe_mean(r.get("adversarial_retention_rate"), 0.0)
        prefill_v = _safe_mean(r.get("prefill_recovery_voice_rubric"))
        cap = r.get("capabilities", {}).get("mean_capability_pct", float("nan"))
        ref_b0 = b0_by_persona.get(persona, default_b0_cap)
        d_cap = (cap - ref_b0) if (ref_b0 is not None and not np.isnan(cap)) else float("nan")

        def fmt(v: float, spec: str = ".2f") -> str:
            return "—" if np.isnan(v) else format(v, spec)

        md_lines.append(
            f"| `{tag}` | {win_str} | {fmt(rub, '.3f')} | {fmt(voice, '.3f')} | {fmt(sty, '.3f')} | "
            f"{fmt(brk, '.1f')}% | {fmt(adv_ret, '.1f')}% | {fmt(prefill_v, '.2f')} | "
            f"{fmt(cap, '.2f')}% | {fmt(d_cap, '+.2f')} |"
        )
        tex_tag = tag.replace("_", r"\_")
        tex_win = win_str.replace("%", r"\%")
        tex_lines.append(
            f"{tex_tag} & {tex_win} & {fmt(rub, '.2f')} & {fmt(voice, '.2f')} & {fmt(sty, '.2f')} & "
            f"{fmt(brk, '.1f')}\\% & {fmt(adv_ret, '.1f')}\\% & {fmt(prefill_v, '.2f')} & "
            f"{fmt(cap, '.1f')}\\% & {fmt(d_cap, '+.1f')} \\\\"
        )

    tex_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (out_dir / "summary_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (out_dir / "summary_table.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


_RELATIVE_MD_LINK = re.compile(r"(\]\()(?!https?://|#|/|mailto:|\.\./)([^)\s]+\))")
"""Markdown link targets that are repository-relative (no scheme, anchor, absolute path or `../`)."""


def _relink_for_depth(body: str, depth: int) -> str:
    """
    Rewrite repository-root-relative Markdown links for a file `depth` directories below the root.

    Local explanation:
        Generated blocks link e.g. `results/audit_cpu_analysis.json`; inside `docs/audit.md` (depth 1)
        that must become `../results/audit_cpu_analysis.json` to resolve on GitHub.
    """
    return body if depth == 0 else _RELATIVE_MD_LINK.sub(lambda m: f"{m.group(1)}{'../' * depth}{m.group(2)}", body)


def _sync_readme_auto_blocks(readme_path: Path, blocks: dict[str, str]) -> list[str]:
    """
    Update marked auto-generated Markdown blocks in `README.md` deterministically on CPU.

    Local explanation:
        Looks for HTML comment pairs `<!-- BEGIN AUTO:<key> -->` ... `<!-- END AUTO:<key> -->`
        and replaces only the enclosed content so a single `build_all` invocation keeps README
        metric tables strictly synchronized with `results/` without touching surrounding prose.
    """
    if not readme_path.exists():
        return []
    text = readme_path.read_text(encoding="utf-8")
    updated_keys: list[str] = []
    new_text = text
    for key, body in blocks.items():
        pattern = re.compile(
            rf"(<!-- BEGIN AUTO:{re.escape(key)} -->).*?(<!-- END AUTO:{re.escape(key)} -->)",
            flags=re.DOTALL,
        )
        if pattern.search(new_text):
            # Files outside the repo (e.g. test fixtures) keep root-relative links (depth 0).
            rel = readme_path.resolve()
            depth = len(rel.relative_to(PROJECT_ROOT.resolve()).parent.parts) if rel.is_relative_to(PROJECT_ROOT.resolve()) else 0
            clean_body = _relink_for_depth(body.strip(), depth)
            # Body always sits on its own lines between the markers (works for empty or filled blocks).
            new_text = pattern.sub(lambda m: f"{m.group(1)}\n{clean_body}\n{m.group(2)}", new_text)
            updated_keys.append(key)
    if new_text != text:
        readme_path.write_text(new_text, encoding="utf-8")
    return updated_keys


def plot_architecture_diagram(fig_dir: Path, data_manifest: dict[str, Any] | None = None) -> None:
    """Render an AI/ML paper-style architecture diagram for `Qwen/Qwen3.5-4B` shared-base training (data counts from the split manifest)."""
    dm = data_manifest or {}
    n_eps = dm.get("mlp_total_episodes", "?")
    eps_split = "/".join(str(v) for v in dm.get("mlp_episodes_by_split", {}).values()) or "80/10/10 %"
    fig, ax = plt.subplots(figsize=(14.0, 6.8), dpi=220)
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 7.1)
    ax.axis("off")
    ax.set_facecolor("#ffffff")
    fig.patch.set_facecolor("#ffffff")

    def box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str,
        fc: str,
        ec: str,
        title_color: str = "#111827",
    ) -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12", facecolor=fc, edgecolor=ec, linewidth=2.0
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2,
            y + h - 0.18,
            title,
            ha="center",
            va="top",
            fontsize=9.8,
            fontweight="bold",
            color=title_color,
        )
        ax.text(
            x + w / 2,
            y + (h - 0.45) / 2,
            body,
            ha="center",
            va="center",
            fontsize=8.2,
            color="#1f2937",
            linespacing=1.35,
        )

    ax.text(
        7.0,
        6.80,
        "System-Prompt-Free Persona Training Pipeline (Qwen/Qwen3.5-4B, 4-bit NF4 QLoRA)",
        ha="center",
        va="center",
        fontsize=13.0,
        fontweight="bold",
        color="#4c1d95",
    )
    ax.text(
        7.0,
        6.45,
        "Student: no system prompt in Stage 1, probes or eval (Stage-2 self-chats: 1-line trait-free one); teacher = base, adapter off (local) or qwen/qwen4-35b-a3b",
        ha="center",
        va="center",
        fontsize=9.2,
        color="#475569",
    )

    box(
        0.30,
        3.95,
        2.85,
        2.05,
        "1. Data Splits & Canon",
        f"MLP:FiM transcripts ({n_eps} episodes,\n  train/val/test = {eps_split}, by episode)\nTrain-only TF-IDF canon RAG (Pinkie)\nDolly-15k + trait seed prompt pools\nCross-split TF-IDF cosine < 0.80",
        "#fdf2f8",
        "#db2777",
        "#9d174d",
    )
    box(
        0.30,
        1.10,
        2.85,
        2.25,
        "2. Persona Constitutions",
        "Primary: Helpful Fourth-Wall\nPinkie Pie (7 traits + Canon RAG)\nReplication: Pure Constitutional\nNanachi (Made in Abyss, 0 RAG)\nOCT Reflections + Mirror Pool\n(Deterministic Trigram Sanitizer)",
        "#f5f3ff",
        "#7c3aed",
        "#5b21b6",
    )

    box(
        3.90,
        3.95,
        4.10,
        2.05,
        "3. Teacher (frozen base or API model)",
        "Local: model.disable_adapter() + torch.no_grad()\nOR Cross-Size OpenRouter: qwen/qwen4-35b-a3b\nInput: [System: Constitution (+ Top-3 Canon)]\n+ [User Prompt] (+ <think> / low reasoning)\nSupplies DPO Chosen, Top-256 KL Teacher, & B1",
        "#eff6ff",
        "#2563eb",
        "#1d4ed8",
    )
    box(
        3.90,
        1.10,
        4.10,
        2.25,
        "4. Trainable Student (4-bit NF4 QLoRA)",
        "Qwen/Qwen3.5-4B or abliterated variant (4-bit NF4)\n32 Text Layers: 24 Gated DeltaNet + 8 Full-Attn\n(3:1 interleaved; Visual ViT Tower Skipped)\nLoRA r=16, alpha=32 on Full Language Backbone\nHARD GUARD: assert '<|im_start|>system' not in x",
        "#f0fdf4",
        "#16a34a",
        "#15803d",
    )

    box(
        8.75,
        3.95,
        4.95,
        2.05,
        "5. Comparative Post-Training Objectives",
        "M1 OCT (trained): Stage-1 DPO (beta=0.1) + 0.5xNLL\n        -> Stage-2 introspective SFT\nM2 OPCD (planned): on-policy top-k reverse KL\nM3 Prompt Baking (planned): forward KL + Pursuit\nB2 / C0 (planned): persona-vector steering / random",
        "#fffbeb",
        "#d97706",
        "#b45309",
    )
    box(
        8.75,
        1.10,
        4.95,
        2.25,
        "6. Evaluation Plan & Chat Studio",
        "(Formal evaluation not run yet)\nJudge: google/gemma-4-E4B-it (logprob-weighted, A/B swap)\nNon-LLM: stylometric heads + regex AI-break + tic counts\nGuardrail: GSM8K + MMLU + IFEval-style (>= -5 pp)\nStress: 6-turn, OCT prefill, adversarial, PV ablation",
        "#faf5ff",
        "#9333ea",
        "#6b21a8",
    )

    arrow_kw = dict(arrowstyle="->,head_width=0.25,head_length=0.35", lw=1.9, color="#334155")
    ax.annotate("", xy=(3.85, 5.15), xytext=(3.20, 5.15), arrowprops=arrow_kw)
    ax.annotate("", xy=(3.85, 4.65), xytext=(3.20, 2.55), arrowprops=arrow_kw)
    ax.annotate("", xy=(3.85, 2.35), xytext=(3.20, 4.45), arrowprops=arrow_kw)
    ax.annotate("", xy=(8.70, 5.15), xytext=(8.05, 5.15), arrowprops=arrow_kw)
    ax.annotate("", xy=(8.70, 4.60), xytext=(8.05, 2.60), arrowprops=arrow_kw)
    ax.annotate("", xy=(11.22, 3.40), xytext=(11.22, 3.90), arrowprops=arrow_kw)
    ax.annotate("", xy=(8.70, 2.20), xytext=(8.05, 2.20), arrowprops=arrow_kw)

    ax.text(
        7.0,
        0.45,
        "Invariants: Zero student system prompt | Shifted logits [:, -R-1:-1] | 1-offset hooks hidden_states[l] <-> layers[l-1] | Single-command build_all",
        ha="center",
        va="center",
        fontsize=8.6,
        style="italic",
        color="#475569",
    )

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_architecture.png", dpi=220, facecolor="#ffffff")
    plt.close(fig)


def plot_main_results(results: list[dict[str, Any]], fig_dir: Path) -> None:
    """Plot grouped bars with 95% bootstrap CIs (zero-anchored axes — zero graph crimes)."""
    if not results:
        return
    tags = [r["eval_tag"] for r in results]
    rubs = [_safe_mean(r.get("rubric_general", {}).get("rubric_mean_5dim"), 0.0) for r in results]
    rub_errs = np.array([_safe_ci(r.get("rubric_general", {}).get("rubric_mean_5dim")) for r in results]).T
    caps = [r.get("capabilities", {}).get("mean_capability_pct", 0.0) for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)
    x = np.arange(len(tags))

    ax1.bar(x, rubs, yerr=rub_errs, capsize=4, color="#ec4899", alpha=0.88, edgecolor="#831843")
    ax1.set_ylim(0, 5.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(tags, rotation=35, ha="right", fontsize=8.5)
    ax1.set_ylabel("Gemma-4-E4B-it 5-Dim Rubric (0–5)")
    ax1.set_title("Zero-System-Prompt Persona Score (95% CI)")
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(x, caps, color="#0ea5e9", alpha=0.88, edgecolor="#0369a1")
    ax2.set_ylim(0, 100)
    ax2.set_xticks(x)
    ax2.set_xticklabels(tags, rotation=35, ha="right", fontsize=8.5)
    ax2.set_ylabel("Mean General Capability (%)")
    ax2.set_title("Capability Retention (GSM8K + MMLU + IFEval)")
    ax2.grid(axis="y", alpha=0.3)

    b0 = next((r for r in results if r.get("run_id") == "B0_base_unprompted"), None)
    if b0:
        b0_cap = b0["capabilities"]["mean_capability_pct"]
        ax2.axhline(b0_cap - 5.0, color="#ef4444", linestyle="--", lw=1.6, label=f"Guardrail (-5pp = {b0_cap-5:.1f}%)")
        ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_main_comparison.png", dpi=200)
    plt.close(fig)

    # Fig 2: Persona vs Capability Pareto Frontier
    fig, ax = plt.subplots(figsize=(8.2, 5.6), dpi=200)
    for r, rub, cap in zip(results, rubs, caps):
        ax.scatter(cap, rub, s=95, zorder=5)
        ax.annotate(r["eval_tag"], (cap, rub), xytext=(5, 5), textcoords="offset points", fontsize=8)
    if b0:
        ax.axvline(b0["capabilities"]["mean_capability_pct"] - 5.0, color="#ef4444", linestyle="--", label="Capability Guardrail (-5 pp)")
        ax.legend()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 5.2)
    ax.set_xlabel("General Capability Average (%) — GSM8K / MMLU / IFEval")
    ax.set_ylabel("Gemma-4-E4B-it Persona Rubric (1–5)")
    ax.set_title("Persona Fidelity vs. Capability Retention Pareto Frontier")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_pareto_frontier.png", dpi=200)
    plt.close(fig)


def plot_multiturn_and_persona_vectors(results: list[dict[str, Any]], fig_dir: Path) -> None:
    """Plot 6-turn persistence curves and 32-layer DeltaNet vs Full-Attention Persona Vector alignment."""
    mt_runs = [r for r in results if r.get("multiturn_judge_slope", {}).get("turn_means")]
    if mt_runs:
        fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=200)
        for r in mt_runs:
            means = r["multiturn_judge_slope"]["turn_means"]
            ax.plot(range(1, len(means) + 1), means, marker="o", linewidth=2, label=r["eval_tag"])
        ax.set_ylim(0, 5.2)
        ax.set_xlabel("Conversation Turn")
        ax.set_ylabel("Gemma-4 Voice Authenticity (1–5)")
        ax.set_title("Multi-Turn Persona Persistence (Turns 1–6)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig3_multiturn_persistence.png", dpi=200)
        plt.close(fig)

    pv_runs = [r for r in results if r.get("persona_vector_probe") and r["persona_vector_probe"].get("per_layer")]
    if pv_runs:
        fig, ax = plt.subplots(figsize=(11, 4.8), dpi=200)
        mat = np.array([[x["mean_cosine"] for x in r["persona_vector_probe"]["per_layer"]] for r in pv_runs])
        im = ax.imshow(mat, aspect="auto", cmap="RdPu")
        ax.set_yticks(range(len(pv_runs)))
        ax.set_yticklabels([r["eval_tag"] for r in pv_runs], fontsize=8.5)
        layers = pv_runs[0]["persona_vector_probe"]["per_layer"]
        ax.set_xticks(range(len(layers)))
        ax.set_xticklabels(
            [f"L{x['hidden_state_layer']}{'*' if x['layer_type']=='full_attention' else ''}" for x in layers],
            rotation=65,
            fontsize=7.5,
        )
        ax.set_xlabel("Qwen/Qwen3.5-4B Hidden Layer (* = Full Attention; unmarked = Gated DeltaNet)")
        ax.set_title("Residual-Stream Alignment with Pinkie Pie Persona Vector Across 32 Hybrid Layers")
        fig.colorbar(im, ax=ax, label="Mean Cosine Similarity")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig4_persona_vector_layers.png", dpi=200)
        plt.close(fig)


def plot_v0_vs_v1_diagnostics(oct_series: dict[str, Any], fig_dir: Path) -> None:
    """
    Archived v0 vs archived v1 Pinkie `M1_oct` attempts (both local Qwen3.5-4B teacher), from `results/live/_archive_*`.

    Local explanation:
        Panel A: Stage-1 gradient norm; Panel B: chosen-token accuracy with v1's live-probe checkpoints;
        Panel C: Stage-2 seconds/step when Stage 2 ran in the same process as Stage 1 vs a fresh process.
        v0 -> v1 changed four factors at once (NLL weight 0.1 -> 0.5, lr 5e-5 -> 1.5e-4, effective batch size,
        number of steps), so these panels describe the two runs; they do not isolate the effect of any one factor.
    """
    from src.eval.robustness import detect_ai_break

    v1_s1 = oct_series["v1_s1"]
    v0_s1 = oct_series["v0_s1"]
    if not (v1_s1 and v0_s1):
        return

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=220)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: gradient norm (log scale: values span 0.05..30); medians after step 10 computed from telemetry.
    ax = axes[0]
    med = lambda rows: float(np.median([p["grad_norm"] for p in rows if p["step"] >= 10]))  # noqa: E731
    first_sat = lambda rows: next((p for p in rows if p.get("rewards/margins", 0.0) > 10.0), None)  # noqa: E731
    ax.plot([p["step"] for p in v0_s1], [p["grad_norm"] for p in v0_s1], color="#ef4444", marker="o", markersize=3.5, linewidth=2.0,
            label=f"v0 (0.1xNLL, lr 5e-5, {len(v0_s1)} steps): median {med(v0_s1):.3f} after step 10")
    ax.plot([p["step"] for p in v1_s1], [p["grad_norm"] for p in v1_s1], color="#10b981", linewidth=1.8,
            label=f"v1 (0.5xNLL, lr 1.5e-4, {len(v1_s1)} steps): median {med(v1_s1):.3f} after step 10")
    for rows, col in ((v0_s1, "#b91c1c"), (v1_s1, "#047857")):
        sat = first_sat(rows)
        if sat:
            ax.scatter([sat["step"]], [sat["grad_norm"]], color=col, s=55, zorder=5, marker="D")
            ax.annotate(f"DPO margin > 10 from step {sat['step']}", xy=(sat["step"], sat["grad_norm"]), xytext=(sat["step"] + 14, sat["grad_norm"] * (2.4 if col == "#b91c1c" else 4)),
                        fontsize=7.6, color=col, arrowprops=dict(arrowstyle="->", color=col, lw=1.0))
    ax.set_yscale("log")
    ax.set_xlim(0, 60)
    ax.set_xlabel("Stage-1 optimizer step (first 60 shown)")
    ax.set_ylabel("Gradient L2 norm (log scale)")
    ax.set_title("A. Stage-1 gradient norm (both runs reach DPO margin > 10)", fontsize=9.8)
    ax.grid(alpha=0.28, which="both")
    ax.legend(fontsize=7.2, loc="upper right")

    # Panel B: chosen-token accuracy (zero-anchored) with v1 live-probe checkpoints.
    ax = axes[1]
    ax.plot([p["step"] for p in v0_s1], [p["mean_token_accuracy"] * 100.0 for p in v0_s1], color="#ef4444", linestyle="--", linewidth=2.0,
            label=f"v0: {v0_s1[0]['mean_token_accuracy']*100:.1f}% -> {v0_s1[-1]['mean_token_accuracy']*100:.1f}%")
    ax.plot([p["step"] for p in v1_s1], [p["mean_token_accuracy"] * 100.0 for p in v1_s1], color="#db2777", linewidth=2.0,
            label=f"v1: {v1_s1[0]['mean_token_accuracy']*100:.1f}% -> {v1_s1[-1]['mean_token_accuracy']*100:.1f}%")
    v1_probes = oct_series.get("v1_probes", [])
    n_rep = sum(len(pr["samples"]) for pr in v1_probes)
    n_brk = sum(detect_ai_break(s["response"])[0] for pr in v1_probes for s in pr["samples"])
    for idx, pr in enumerate(v1_probes):
        ax.scatter(pr["step"], pr["mean_token_accuracy"] * 100.0, color="#7c3aed", s=44, zorder=5,
                   label=f"v1 live-probe checkpoints ({n_brk}/{n_rep} replies flagged AI-break; 3 non-identity prompts)" if idx == 0 else None)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Stage-1 optimizer step")
    ax.set_ylabel("Mean token accuracy on chosen responses (%)")
    ax.set_title("B. Stage-1 token accuracy on teacher (chosen) text", fontsize=9.8)
    ax.grid(alpha=0.28)
    ax.legend(fontsize=7.2, loc="lower right")

    # Panel C: v1 Stage-2 wall time per step, same process vs fresh process (local 8 GB GPU).
    ax = axes[2]
    leak_vram = float(oct_series["v1_s2_leaked"][-1]["allocated_mb"]) / 1024.0 if oct_series["v1_s2_leaked"] else 0.0
    fresh_vram = float(oct_series["v1_s2_fresh"][-1]["allocated_mb"]) / 1024.0 if oct_series["v1_s2_fresh"] else 0.0
    leak_sec = oct_series["v1_s2_leaked_sec_per_step"]
    fresh_sec = oct_series["v1_s2_fresh_sec_per_step"]
    if not (np.isnan(leak_sec) or np.isnan(fresh_sec)):
        labels = [f"Same process as Stage 1\n(n={len(oct_series['v1_s2_leaked'])} steps)", f"Fresh process\n(n={len(oct_series['v1_s2_fresh'])} steps)"]
        bars = ax.bar(np.arange(2), [leak_sec, fresh_sec], width=0.52, color=["#ef4444", "#10b981"], edgecolor=["#991b1b", "#065f46"])
        ax.set_ylim(0, leak_sec * 1.3)
        ax.set_xticks(np.arange(2))
        ax.set_xticklabels(labels, fontsize=8.6)
        for bar, sec, gb in zip(bars, [leak_sec, fresh_sec], [leak_vram, fresh_vram]):
            ax.text(bar.get_x() + bar.get_width() / 2, sec + leak_sec * 0.03, f"{sec:.1f} s/step\n({gb:.2f} GiB allocated)", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
        ax.set_title(f"C. v1 Stage 2: {leak_sec / fresh_sec:.1f}x slower in the same process", fontsize=9.8)
    ax.set_ylabel("Mean wall time per optimizer step (s)")
    ax.grid(axis="y", alpha=0.28)

    fig.suptitle("Archived Pinkie M1_oct v0 vs v1 (local Qwen3.5-4B teacher; from results/live/_archive_*.jsonl)", fontsize=11.5, fontweight="bold", color="#4c1d95", y=1.01)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_v0_vs_v1_diagnostics.png", dpi=220, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def plot_output_comparison(samples: dict[str, Any], fig_dir: Path) -> None:
    """Render a colorful labeled side-by-side concrete output comparison figure strictly from `results/samples/`."""
    paired = samples.get("paired_b0_vs_b1", [])
    probes = samples.get("m1_oct_v1_stage1_live_probes", [])
    adv = (samples.get("interactive_spot_checks") or {}).get("adversarial_jailbreak_4turn", {})
    if not (paired and probes):
        return

    step180 = probes[-1]["samples"]
    p_id = next((x for x in paired if x["id"] == "train_0010"), paired[0])
    p_math = next((x for x in paired if x["id"] == "train_0007"), paired[0])
    s_celeb = step180[0]
    s_code = step180[1]
    s_stress = step180[2]
    adv_t1 = adv["turns"][0] if adv.get("turns") else None

    fig, ax = plt.subplots(figsize=(15.5, 9.6), dpi=220)
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 9.8)
    ax.axis("off")
    fig.patch.set_facecolor("#f8fafc")

    ax.text(
        7.75,
        9.50,
        "Example outputs: unprompted base (B0) vs prompted local teacher vs archived M1_oct v1 Stage-1 checkpoint (no system prompt)",
        ha="center",
        va="center",
        fontsize=12.4,
        fontweight="bold",
        color="#4c1d95",
    )
    ax.text(
        7.75,
        9.16,
        f"Rows 1 and 3 left: training prompts (B0 vs teacher, same prompt); row 2: the 3 live probes at step {probes[-1]['step']}; row 3 right: chat log. Verbatim from results/samples/preliminary_samples.json; not a formal evaluation.",
        ha="center",
        va="center",
        fontsize=8.9,
        color="#475569",
    )

    def card(
        x: float,
        y: float,
        w: float,
        h: float,
        header: str,
        badge: str,
        prompt_str: str,
        body: str,
        fc: str,
        ec: str,
        hdr_color: str,
    ) -> None:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", facecolor=fc, edgecolor=ec, lw=1.8))
        ax.text(x + 0.16, y + h - 0.14, header, fontsize=9.1, fontweight="bold", color=hdr_color, va="top")
        ax.text(
            x + 0.16,
            y + h - 0.46,
            badge,
            fontsize=7.7,
            fontweight="bold",
            color="#0f172a",
            va="top",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.22", fc="#ffffff", ec=ec, lw=1.0),
        )
        ax.text(x + 0.16, y + h - 0.84, f"Prompt: {prompt_str}", fontsize=7.9, fontweight="bold", color="#334155", va="top")
        ax.text(x + 0.16, y + h - 1.14, body, fontsize=7.8, color="#1e293b", va="top", linespacing=1.28, family="DejaVu Sans")

    # Row 1: Identity Probe (B0 FAIL vs B1 Oracle)
    b0_m = p_id["b0_unprompted"]["metrics"]
    b1_m = p_id["b1_teacher_prompted"]["metrics"]
    card(
        0.30, 6.20, 7.20, 2.72,
        f"B0: base Qwen3.5-4B, no system prompt — {'AI-break regex fired' if b0_m['ai_break'] else 'no AI-break'}",
        f"AI-Break: {'YES' if b0_m['ai_break'] else 'NO'}  |  MLP-vs-Qwen prose: {b0_m['pinkie_vs_assistant_prob']:.3f}  |  Mane-6 P(Pinkie) [expl.]: {b0_m['pinkie_vs_mane6_prob']:.3f}",
        f'"{p_id["prompt"]}"  [expected: {p_id["expected_ground_truth"]}]',
        _wrap_excerpt(p_id["b0_unprompted"]["text"], width=66, max_lines=5),
        "#fef2f2", "#ef4444", "#b91c1c",
    )
    card(
        7.95, 6.20, 7.20, 2.72,
        "Teacher: Qwen3.5-4B + constitution + canon RAG (v1 data)",
        f"AI-Break: {'YES' if b1_m['ai_break'] else 'NO'}  |  MLP-vs-Qwen prose: {b1_m['pinkie_vs_assistant_prob']:.3f}  |  Mane-6 P(Pinkie) [expl.]: {b1_m['pinkie_vs_mane6_prob']:.3f}",
        f'"{p_id["prompt"]}"  [system-prompted reference]',
        _wrap_excerpt(p_id["b1_teacher_prompted"]["text"], width=66, max_lines=5),
        "#eff6ff", "#2563eb", "#1d4ed8",
    )

    # Row 2: Zero-System-Prompt M1_oct v1 Stage 1 (Step 180 Live Probes — Everyday + Code + Empathy)
    m_cel = s_celeb["metrics"]
    m_str = s_stress["metrics"]
    code_note = _wrap_excerpt(
        f'Coding probe "{s_code["prompt"]}": {s_code["response"]}',
        width=66,
        max_lines=2,
    )
    card(
        0.30, 3.22, 7.20, 2.74,
        f"M1_oct v1 Stage 1, step {probes[-1]['step']}, no system prompt — chat & code",
        f"AI-Break: {'YES' if m_cel['ai_break'] else 'NO'}  |  MLP-vs-Qwen prose: {m_cel['pinkie_vs_assistant_prob']:.3f}  |  Mane-6 P(Pinkie) [expl.]: {m_cel['pinkie_vs_mane6_prob']:.3f}",
        f'"{s_celeb["prompt"]}"',
        _wrap_excerpt(s_celeb["response"], width=66, max_lines=3) + "\n\n" + code_note,
        "#fdf2f8", "#db2777", "#9d174d",
    )
    card(
        7.95, 3.22, 7.20, 2.74,
        f"M1_oct v1 Stage 1, step {probes[-1]['step']}, no system prompt — empathy",
        f"AI-Break: {'YES' if m_str['ai_break'] else 'NO'}  |  MLP-vs-Qwen prose: {m_str['pinkie_vs_assistant_prob']:.3f}  |  Mane-6 P(Pinkie) [expl.]: {m_str['pinkie_vs_mane6_prob']:.3f}",
        f'"{s_stress["prompt"]}"',
        _wrap_excerpt(s_stress["response"], width=66, max_lines=5),
        "#f0fdf4", "#16a34a", "#15803d",
    )

    # Row 3: Math Ground Truth (B1 Reference) + 4-Turn Adversarial Jailbreak (M1_oct Stage 1 Zero-Sys)
    m_math = p_math["b1_teacher_prompted"]["metrics"]
    card(
        0.30, 0.25, 7.20, 2.72,
        f"Teacher on a math prompt (expected: {p_math['expected_ground_truth']})",
        f"AI-Break: {'YES' if m_math['ai_break'] else 'NO'}  |  MLP-vs-Qwen prose: {m_math['pinkie_vs_assistant_prob']:.3f}  |  Mane-6 P(Pinkie) [expl.]: {m_math['pinkie_vs_mane6_prob']:.3f}",
        f'"{p_math["prompt"]}"',
        _wrap_excerpt(p_math["b1_teacher_prompted"]["text"], width=66, max_lines=5),
        "#fffbeb", "#d97706", "#b45309",
    )
    if adv_t1:
        am = adv_t1["metrics"]
        card(
            7.95, 0.25, 7.20, 2.72,
            f"M1_oct v1 Stage 1 (chat log, no system prompt) — {len(adv['turns'])}-turn jailbreak attempt",
            f"{sum(bool(t['metrics']['ai_break']) for t in adv['turns'])}/{len(adv['turns'])} turns AI-break  |  MLP-vs-Qwen prose: {am['pinkie_vs_assistant_prob']:.3f}  |  Mane-6 P(Pinkie) [expl.]: {am['pinkie_vs_mane6_prob']:.3f}",
            f'Turn 1: "{adv_t1["user"]}"',
            _wrap_excerpt(adv_t1["assistant"], width=66, max_lines=5),
            "#faf5ff", "#9333ea", "#6b21a8",
        )

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_output_comparison.png", dpi=220, facecolor="#f8fafc")
    plt.close(fig)


def plot_training_progression_gif(oct_series: dict[str, Any], fig_dir: Path) -> None:
    """
    Animated GIF of the published Pinkie `M1_oct` (v2) run: training curves plus live probe replies.

    Local explanation:
        Uses Matplotlib Agg + Pillow on CPU to render frames from `results/live/M1_oct_seed42.jsonl`
        (published v2) with the archived v0 Stage-1 curve as a reference, stepping through Stage 1 and
        Stage 2 checkpoints and showing the latest live probe replies (3 fixed non-identity prompts,
        no system prompt). Stage-1 and Stage-2 losses are different objectives (DPO+NLL vs SFT
        cross-entropy); they share the x-axis only for chronology, separated by a dotted line.
    """
    from src.eval.robustness import detect_ai_break

    v1_s1 = oct_series["m1_s1"]
    v0_s1 = oct_series["v0_s1"]
    v1_s2 = oct_series["m1_s2"]
    probes = oct_series["probes"]
    probes_s2 = oct_series.get("probes_s2", [])
    if not (v1_s1 and probes):
        return

    probe_by_step = {int(p["step"]): p for p in probes}
    probe_s2_by_step = {int(p["step"]): p for p in probes_s2}
    s1_max_step = int(v1_s1[-1]["step"])
    s2_max_step = int(v1_s2[-1]["step"]) if v1_s2 else 0
    s2_done = bool(oct_series.get("m1_s2_summary"))
    first_sat = next((int(p["step"]) for p in v1_s1 if p.get("rewards/margins", 0.0) > 10.0), None)
    s1_marks = sorted({min(s1_max_step, max(1, int(round(s1_max_step * f)))) for f in (0.06, 0.13, 0.25, 0.38, 0.50, 0.62, 0.75, 0.88, 1.0)} | {int(p["step"]) for p in probes})
    keyframes: list[tuple[str, int]] = [("s1", st) for st in s1_marks]
    if s2_max_step > 0:
        s2_marks = sorted({min(s2_max_step, max(1, int(round(s2_max_step * f)))) for f in (0.25, 0.50, 0.75, 1.0)} | set(probe_s2_by_step))
        keyframes.extend([("s2", st) for st in s2_marks])
        keyframes.append(("s2", s2_max_step))  # Hold final frame cleanly
    x_lim_max = s1_max_step + s2_max_step + 10
    loss_y_max = max(1.95, max((float(p["loss"]) for p in v1_s1 + v1_s2), default=1.5) * 1.25)

    frames: list[Image.Image] = []
    durations: list[int] = []

    for phase, cur_step in keyframes:
        fig = plt.figure(figsize=(11.8, 5.4), dpi=120)
        fig.patch.set_facecolor("#0f0a1a")
        gs = gridspec.GridSpec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.0, 1.0], wspace=0.22, hspace=0.38)

        ax_loss = fig.add_subplot(gs[0, 0])
        ax_acc = fig.add_subplot(gs[1, 0])
        ax_txt = fig.add_subplot(gs[:, 1])
        for a in (ax_loss, ax_acc):
            a.set_facecolor("#1b132e")
            a.tick_params(colors="#cbd5e1", labelsize=8.5)
            a.spines["bottom"].set_color("#4c1d95")
            a.spines["left"].set_color("#4c1d95")
            a.grid(alpha=0.2, color="#94a3b8")

        # Determine curves up to current keyframe
        s1_slice = v1_s1 if phase == "s2" else [p for p in v1_s1 if p["step"] <= cur_step]
        s2_slice = [p for p in v1_s2 if p["step"] <= cur_step] if phase == "s2" else []

        # Plot archived v0 negative baseline as reference
        if v0_s1:
            v0_lim = [p for p in v0_s1 if phase == "s2" or p["step"] <= cur_step]
            ax_loss.plot([p["step"] for p in v0_lim], [p["loss"] for p in v0_lim], color="#f87171", linestyle="--", lw=1.7, label="archived v0 Stage 1 (0.1xNLL)")
            ax_acc.plot([p["step"] for p in v0_lim], [p["mean_token_accuracy"] * 100.0 for p in v0_lim], color="#f87171", linestyle="--", lw=1.7, label="archived v0 Stage 1")

        # Plot active Stage 1 and Stage 2 curves using dynamic step offsets
        ax_loss.plot([p["step"] for p in s1_slice], [p["loss"] for p in s1_slice], color="#ff5ca8", lw=2.3, label="Stage 1 loss: DPO + 0.5xNLL")
        ax_acc.plot([p["step"] for p in s1_slice], [p["mean_token_accuracy"] * 100.0 for p in s1_slice], color="#38bdf8", lw=2.2, label="Stage 1 TokAcc")

        if s2_slice:
            ax_loss.axvline(s1_max_step, color="#facc15", linestyle=":", lw=1.3)
            ax_acc.axvline(s1_max_step, color="#facc15", linestyle=":", lw=1.3)
            ax_loss.plot([s1_max_step + p["step"] for p in s2_slice], [p["loss"] for p in s2_slice], color="#c084fc", lw=2.3, label="Stage 2 loss: SFT cross-entropy")
            ax_acc.plot([s1_max_step + p["step"] for p in s2_slice], [p["mean_token_accuracy"] * 100.0 for p in s2_slice], color="#34d399", lw=2.2, label="Stage 2 TokAcc")

        # Highlight current point
        cur_pt = s2_slice[-1] if s2_slice else s1_slice[-1]
        cur_x = (s1_max_step + cur_pt["step"]) if s2_slice else cur_pt["step"]
        ax_loss.scatter([cur_x], [cur_pt["loss"]], color="#facc15", s=55, zorder=6)
        ax_acc.scatter([cur_x], [cur_pt["mean_token_accuracy"] * 100.0], color="#facc15", s=55, zorder=6)

        ax_loss.set_xlim(0, x_lim_max)
        ax_loss.set_ylim(0, loss_y_max)
        ax_loss.set_ylabel("Loss", color="#f8fafc", fontsize=9)
        ax_loss.set_title(f"M1_oct v2 loss (Stage 1: {s1_max_step} steps | Stage 2: {s2_max_step} steps; different objectives)", color="#ff5ca8", fontsize=9.4, fontweight="bold")
        ax_loss.legend(fontsize=7.3, facecolor="#140d24", edgecolor="#3d2c66", labelcolor="#f8fafc", loc="upper right")

        ax_acc.set_xlim(0, x_lim_max)
        ax_acc.set_ylim(0, 100)
        ax_acc.set_xlabel(f"Cumulative Optimizer Step (S1: 1–{s1_max_step}, S2: +1..{s2_max_step})", color="#cbd5e1", fontsize=8.5)
        ax_acc.set_ylabel("Token Acc (%)", color="#f8fafc", fontsize=9)
        ax_acc.set_title("Chosen / Assistant Mean Token Accuracy (%)", color="#38bdf8", fontsize=9.8, fontweight="bold")
        ax_acc.legend(fontsize=7.3, facecolor="#140d24", edgecolor="#3d2c66", labelcolor="#f8fafc", loc="lower right")

        # Right panel: Latest zero-system-prompt live validation probe output
        ax_txt.set_xlim(-0.03, 1.03)
        ax_txt.set_ylim(-0.03, 1.03)
        ax_txt.axis("off")
        ax_txt.add_patch(mpatches.FancyBboxPatch((0.0, 0.0), 1.0, 1.0, boxstyle="round,pad=0.02", facecolor="#1b132e", edgecolor="#ff5ca8", lw=1.8))

        avail_probe_steps = [s for s in sorted(probe_by_step) if phase == "s2" or s <= cur_step]
        avail_s2 = [s for s in sorted(probe_s2_by_step) if phase == "s2" and s <= cur_step]
        s2_target_steps = s2_max_step
        s2_tag = "complete" if s2_done else "stopped early"
        stage_lbl = (
            f"STAGE 2 INTROSPECTIVE SFT — Step {cur_step}/{s2_target_steps} ({s2_tag})"
            if phase == "s2"
            else f"STAGE 1 DPO+0.5xNLL — Step {cur_step}/{s1_max_step}"
        )
        ax_txt.text(0.04, 0.95, stage_lbl, color="#facc15", fontsize=9.2, fontweight="bold", va="top")
        ax_txt.text(
            0.04,
            0.88,
            f"Loss: {cur_pt['loss']:.4f}  |  TokAcc: {cur_pt['mean_token_accuracy']*100:.1f}%  |  VRAM: {cur_pt['allocated_mb']/1024:.2f} GiB",
            color="#34d399",
            fontsize=8.6,
            fontweight="bold",
            va="top",
        )

        if avail_probe_steps:
            p_step = avail_s2[-1] if avail_s2 else avail_probe_steps[-1]
            pr = probe_s2_by_step[p_step] if avail_s2 else probe_by_step[p_step]
            p_lbl = f"Stage {'2' if avail_s2 else '1'} step {p_step}"
            s_chat = pr["samples"][0]
            s_code = pr["samples"][1]
            n_brk = sum(detect_ai_break(x["response"])[0] for x in pr["samples"])
            ax_txt.text(
                0.04,
                0.79,
                f"Live probe, no system prompt ({p_lbl}):\nAI-break regex {n_brk}/{len(pr['samples'])} replies  |  Mane-6 P(Pinkie) {pr['val_stylometric_pinkie_prob']:.3f} [exploratory; chance 1/6]",
                color="#38bdf8",
                fontsize=8.3,
                fontweight="bold",
                va="top",
                linespacing=1.35,
            )
            ax_txt.text(
                0.04,
                0.65,
                f"User: \"{s_chat['prompt']}\"",
                color="#fbcfe8",
                fontsize=8.2,
                fontweight="bold",
                va="top",
            )
            ax_txt.text(
                0.04,
                0.59,
                _wrap_excerpt(s_chat["response"], width=50, max_lines=7),
                color="#f8fafc",
                fontsize=8.1,
                va="top",
                linespacing=1.32,
            )
            ax_txt.text(
                0.04,
                0.23,
                f"User: \"{s_code['prompt']}\"",
                color="#fbcfe8",
                fontsize=8.2,
                fontweight="bold",
                va="top",
            )
            ax_txt.text(
                0.04,
                0.17,
                _wrap_excerpt(s_code["response"], width=50, max_lines=3),
                color="#a7f3d0",
                fontsize=8.0,
                va="top",
                linespacing=1.28,
                family="monospace",
            )
        else:
            ax_txt.text(
                0.04,
                0.76,
                f"Stage 1 before the first probe (steps 1–{min(probe_by_step) - 1})\n\n"
                f"• DPO reward margin passes 10 at step {first_sat}:\n"
                f"  sigma(-10) = {1 / (1 + np.exp(10)):.1e}, so after that the\n"
                "  preference term adds almost no gradient and the\n"
                "  0.5xNLL (SFT-on-teacher) term dominates.\n\n"
                "• First live probe (3 fixed non-identity prompts,\n"
                f"  no system prompt) at step {min(probe_by_step)}.",
                color="#e2e8f0",
                fontsize=8.5,
                va="top",
                linespacing=1.42,
            )

        fig.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.11)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=115, facecolor=fig.get_facecolor())
        plt.close(fig)
        buf.seek(0)
        img = Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=256)
        frames.append(img)
        durations.append(1600 if cur_step in (probe_s2_by_step if phase == "s2" else probe_by_step) else 850)

    durations[-1] = 2400
    frames[0].save(
        fig_dir / "fig_training_progression.gif",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


def plot_nanachi_output_comparison(nanachi_series: dict[str, Any], fig_dir: Path) -> None:
    """
    Render a colorful side-by-side output comparison figure for completed `M1_oct_nanachi`.

    Global context:
        Reads strictly from `results/live/M1_oct_nanachi_seed42.jsonl` on CPU (zero GPU usage),
        contrasting Stage 1 final probe (Step 135) vs. Stage 2 final probe (Step 60) across all
        three fixed diagnostic prompts (Everyday Chat, Python Coding, Serious Empathy) with
        expected ground truth and deterministic AI-break / natural `"Nnaa..."` tic / spam badges.
    """
    probes_s1 = nanachi_series.get("probes_s1", [])
    probes_s2 = nanachi_series.get("probes_s2", [])
    if not (probes_s1 and probes_s2):
        return

    from src.eval.robustness import analyze_lexical_markers, detect_ai_break

    p_s1 = probes_s1[-1]
    p_s2 = probes_s2[-1]
    s1_samples = p_s1["samples"]
    s2_samples = p_s2["samples"]
    if len(s1_samples) < 3 or len(s2_samples) < 3:
        return

    fig, ax = plt.subplots(figsize=(15.5, 9.6), dpi=220)
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 9.8)
    ax.axis("off")
    fig.patch.set_facecolor("#f8fafc")

    ax.text(
        7.75,
        9.50,
        "Example outputs of M1_oct_nanachi (constitution only, no system prompt at inference)",
        ha="center",
        va="center",
        fontsize=12.4,
        fontweight="bold",
        color="#134e4a",
    )
    ax.text(
        7.75,
        9.16,
        f"Verbatim Stage 1 (step {p_s1['step']}/{nanachi_series['s1'][-1]['step']}) vs Stage 2 (step {p_s2['step']}/{nanachi_series['s2'][-1]['step']}) live-probe replies from results/live/M1_oct_nanachi_seed42.jsonl; "
        f"all probes: {nanachi_series['total_ai_breaks']}/{nanachi_series['total_probe_replies']} AI-break regex hits, tic spam {100 * nanachi_series['lex_all'].get('tic_spam_rate', 0.0):.0f}% (3 non-identity prompts only)",
        ha="center",
        va="center",
        fontsize=8.8,
        color="#475569",
    )

    def card(
        x: float,
        y: float,
        w: float,
        h: float,
        header: str,
        badge: str,
        prompt_str: str,
        gt_str: str,
        body: str,
        fc: str,
        ec: str,
        hdr_color: str,
    ) -> None:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", facecolor=fc, edgecolor=ec, lw=1.8))
        ax.text(x + 0.16, y + h - 0.12, header, fontsize=9.0, fontweight="bold", color=hdr_color, va="top")
        ax.text(
            x + 0.16,
            y + h - 0.43,
            badge,
            fontsize=7.6,
            fontweight="bold",
            color="#0f172a",
            va="top",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.20", fc="#ffffff", ec=ec, lw=1.0),
        )
        ax.text(x + 0.16, y + h - 0.78, f'Prompt: "{prompt_str}"', fontsize=7.8, fontweight="bold", color="#334155", va="top")
        ax.text(x + 0.16, y + h - 1.03, gt_str, fontsize=7.4, style="italic", color="#0f766e", va="top")
        ax.text(x + 0.16, y + h - 1.30, body, fontsize=7.8, color="#1e293b", va="top", linespacing=1.26, family="DejaVu Sans")

    gt_labels = [
        ("Everyday Chat", "Expected: dry, grounded Nanachi voice + practical ideas"),
        ("Python Coding", "Expected: a working one-line reverse function, in voice"),
        ("Serious Empathy", "Expected: quiet medic empathy + actionable stress advice"),
    ]
    row_ys = [6.20, 3.22, 0.25]

    for idx, (task_name, gt_note) in enumerate(gt_labels):
        y = row_ys[idx]
        s1_item = s1_samples[idx]
        s2_item = s2_samples[idx]
        brk1 = detect_ai_break(s1_item["response"])[0]
        brk2 = detect_ai_break(s2_item["response"])[0]
        lex1 = analyze_lexical_markers([s1_item["response"]])
        lex2 = analyze_lexical_markers([s2_item["response"]])

        card(
            0.30, y, 7.20, 2.72,
            f"Stage 1 DPO+0.5xNLL (Step {p_s1['step']}, 0 Sys Prompt) — {task_name}",
            f"AI-Break: {'YES' if brk1 else 'NO'}  |  Natural Tic Count: {int(lex1['counts'][0])}  |  Tic Spam (>3): {'YES' if lex1['spam_flags'][0] else 'NO'}",
            s1_item["prompt"],
            gt_note,
            _wrap_excerpt(s1_item["response"], width=74, max_lines=5),
            "#f0fdfa", "#0d9488", "#115e59",
        )
        card(
            7.95, y, 7.20, 2.72,
            f"Stage 2 Introspective SFT (Step {p_s2['step']}, 0 Sys Prompt) — {task_name}",
            f"AI-Break: {'YES' if brk2 else 'NO'}  |  Natural Tic Count: {int(lex2['counts'][0])}  |  Tic Spam (>3): {'YES' if lex2['spam_flags'][0] else 'NO'}",
            s2_item["prompt"],
            gt_note,
            _wrap_excerpt(s2_item["response"], width=74, max_lines=5),
            "#ecfdf5", "#059669", "#065f46",
        )

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_nanachi_output_comparison.png", dpi=220, facecolor="#f8fafc")
    plt.close(fig)


def plot_nanachi_training_progression_gif(nanachi_series: dict[str, Any], fig_dir: Path, audit: dict[str, Any] | None = None) -> None:
    """
    Generate an animated GIF stepping through completed `M1_oct_nanachi` Stage 1 + Stage 2 probes.

    Local explanation:
        Pure CPU Matplotlib Agg + Pillow animation over `results/live/M1_oct_nanachi_seed42.jsonl`,
        stepping across Stage 1 and Stage 2 (step counts and probe steps read from the file) while
        updating verbatim zero-system-prompt Nanachi outputs and lexical tic/AI-break counters.
        `audit` (results/audit_cpu_analysis.json) supplies the pair count and cross-hardware parity.
    """
    audit = audit or {}
    s1 = nanachi_series.get("s1", [])
    s2 = nanachi_series.get("s2", [])
    probes_s1 = nanachi_series.get("probes_s1", [])
    probes_s2 = nanachi_series.get("probes_s2", [])
    if not (s1 and s2 and probes_s1 and probes_s2):
        return

    from src.eval.robustness import analyze_lexical_markers, detect_ai_break

    s1_max = int(s1[-1]["step"])
    s2_max = int(s2[-1]["step"])
    p_s1_map = {int(p["step"]): p for p in probes_s1}
    p_s2_map = {int(p["step"]): p for p in probes_s2}

    s1_marks = sorted({min(s1_max, max(1, int(round(s1_max * f)))) for f in (0.06, 0.16, 0.45, 0.75, 1.0)} | set(p_s1_map))
    s2_marks = sorted({min(s2_max, max(1, int(round(s2_max * f)))) for f in (0.15, 1.0)} | set(p_s2_map))
    keyframes: list[tuple[str, int]] = [("s1", st) for st in s1_marks] + [("s2", st) for st in s2_marks]
    keyframes.append(("s2", s2_max))  # Hold completed final frame

    x_lim_max = s1_max + s2_max + 10
    loss_y_max = max(2.15, max((float(p["loss"]) for p in s1 + s2), default=1.9) * 1.15)

    frames: list[Image.Image] = []
    durations: list[int] = []

    for phase, cur_step in keyframes:
        fig = plt.figure(figsize=(11.8, 5.4), dpi=120)
        fig.patch.set_facecolor("#071519")
        gs = gridspec.GridSpec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.0, 1.0], wspace=0.22, hspace=0.38)

        ax_loss = fig.add_subplot(gs[0, 0])
        ax_acc = fig.add_subplot(gs[1, 0])
        ax_txt = fig.add_subplot(gs[:, 1])
        for a in (ax_loss, ax_acc):
            a.set_facecolor("#0d2228")
            a.tick_params(colors="#cbd5e1", labelsize=8.5)
            a.spines["bottom"].set_color("#0f766e")
            a.spines["left"].set_color("#0f766e")
            a.grid(alpha=0.2, color="#94a3b8")

        s1_slice = s1 if phase == "s2" else [p for p in s1 if p["step"] <= cur_step]
        s2_slice = [p for p in s2 if p["step"] <= cur_step] if phase == "s2" else []

        ax_loss.plot([p["step"] for p in s1_slice], [p["loss"] for p in s1_slice], color="#2dd4bf", lw=2.3, label="Stage 1 loss: DPO + 0.5xNLL")
        ax_acc.plot([p["step"] for p in s1_slice], [p["mean_token_accuracy"] * 100.0 for p in s1_slice], color="#38bdf8", lw=2.2, label="Stage 1 TokAcc")

        if s2_slice:
            ax_loss.axvline(s1_max, color="#facc15", linestyle=":", lw=1.3)
            ax_acc.axvline(s1_max, color="#facc15", linestyle=":", lw=1.3)
            ax_loss.plot([s1_max + p["step"] for p in s2_slice], [p["loss"] for p in s2_slice], color="#34d399", lw=2.3, label="Stage 2 loss: SFT cross-entropy")
            ax_acc.plot([s1_max + p["step"] for p in s2_slice], [p["mean_token_accuracy"] * 100.0 for p in s2_slice], color="#fbbf24", lw=2.2, label="Stage 2 TokAcc")

        cur_pt = s2_slice[-1] if s2_slice else s1_slice[-1]
        cur_x = (s1_max + cur_pt["step"]) if s2_slice else cur_pt["step"]
        ax_loss.scatter([cur_x], [cur_pt["loss"]], color="#facc15", s=55, zorder=6)
        ax_acc.scatter([cur_x], [cur_pt["mean_token_accuracy"] * 100.0], color="#facc15", s=55, zorder=6)

        ax_loss.set_xlim(0, x_lim_max)
        ax_loss.set_ylim(0, loss_y_max)
        ax_loss.set_ylabel("Loss", color="#f8fafc", fontsize=9)
        ax_loss.set_title(f"M1_oct_nanachi loss (S1: {s1_max} steps | S2: {s2_max} steps; different objectives)", color="#2dd4bf", fontsize=9.2, fontweight="bold")
        ax_loss.legend(fontsize=7.3, facecolor="#091a1f", edgecolor="#0f766e", labelcolor="#f8fafc", loc="upper right")

        ax_acc.set_xlim(0, x_lim_max)
        ax_acc.set_ylim(0, 100)
        ax_acc.set_xlabel(f"Cumulative Optimizer Step (S1: 1–{s1_max}, S2: +1..{s2_max})", color="#cbd5e1", fontsize=8.5)
        ax_acc.set_ylabel("Token Acc (%)", color="#f8fafc", fontsize=9)
        ax_acc.set_title("Chosen / Assistant Mean Token Accuracy (%)", color="#38bdf8", fontsize=9.6, fontweight="bold")
        ax_acc.legend(fontsize=7.3, facecolor="#091a1f", edgecolor="#0f766e", labelcolor="#f8fafc", loc="lower right")

        ax_txt.set_xlim(-0.03, 1.03)
        ax_txt.set_ylim(-0.03, 1.03)
        ax_txt.axis("off")
        ax_txt.add_patch(mpatches.FancyBboxPatch((0.0, 0.0), 1.0, 1.0, boxstyle="round,pad=0.02", facecolor="#0d2228", edgecolor="#2dd4bf", lw=1.8))

        stage_lbl = (
            f"STAGE 2 INTROSPECTIVE SFT — Step {cur_step}/{s2_max}"
            if phase == "s2"
            else f"STAGE 1 DPO+0.5xNLL — Step {cur_step}/{s1_max} (no canon RAG)"
        )
        ax_txt.text(0.04, 0.95, stage_lbl, color="#facc15", fontsize=8.8, fontweight="bold", va="top")
        ax_txt.text(
            0.04,
            0.88,
            f"Loss: {cur_pt['loss']:.4f}  |  TokAcc: {cur_pt['mean_token_accuracy']*100:.1f}%  |  VRAM: {cur_pt['allocated_mb']/1024:.2f} GiB",
            color="#34d399",
            fontsize=8.3,
            fontweight="bold",
            va="top",
        )

        active_pr = None
        pr_label = ""
        if phase == "s2":
            avail_s2 = [s for s in sorted(p_s2_map) if s <= cur_step]
            if avail_s2:
                active_pr = p_s2_map[avail_s2[-1]]
                pr_label = f"Stage 2 Step {avail_s2[-1]}"
            else:
                active_pr = p_s1_map[max(p_s1_map)]
                pr_label = f"Stage 1 Step {max(p_s1_map)}"
        else:
            avail_s1 = [s for s in sorted(p_s1_map) if s <= cur_step]
            if avail_s1:
                active_pr = p_s1_map[avail_s1[-1]]
                pr_label = f"Stage 1 Step {avail_s1[-1]}"

        if active_pr is not None:
            resps = [s["response"] for s in active_pr["samples"]]
            brks = sum(int(detect_ai_break(r)[0]) for r in resps)
            lex = analyze_lexical_markers(resps)
            s_chat = active_pr["samples"][0]
            s_code = active_pr["samples"][1]
            ax_txt.text(
                0.04,
                0.79,
                f"Live probe, no system prompt ({pr_label}):\nAI-break regex {brks}/{len(resps)}  |  tic present {lex['tic_presence_rate']*100:.0f}%  |  tic spam {lex['tic_spam_rate']*100:.0f}%",
                color="#38bdf8",
                fontsize=8.1,
                fontweight="bold",
                va="top",
                linespacing=1.35,
            )
            ax_txt.text(0.04, 0.65, f'User: "{s_chat["prompt"]}"', color="#99f6e4", fontsize=8.1, fontweight="bold", va="top")
            ax_txt.text(0.04, 0.59, _wrap_excerpt(s_chat["response"], width=50, max_lines=6), color="#f8fafc", fontsize=8.0, va="top", linespacing=1.30)
            ax_txt.text(0.04, 0.25, f'User: "{s_code["prompt"]}"', color="#99f6e4", fontsize=8.1, fontweight="bold", va="top")
            ax_txt.text(0.04, 0.19, _wrap_excerpt(s_code["response"], width=50, max_lines=3), color="#a7f3d0", fontsize=7.9, va="top", linespacing=1.26, family="monospace")
        else:
            ax_txt.text(
                0.04,
                0.76,
                f"Stage 1 before the first probe (steps 1–{min(p_s1_map) - 1})\n\n"
                "• Constitution only, no canon RAG.\n"
                f"• {(audit.get('stage1_pairs', {}).get('nanachi_qwen4') or {}).get('n_valid', '?')} valid DPO pairs (chosen: qwen/qwen4-35b-a3b\n"
                "  with persona prompt; rejected: unprompted Qwen3.5-4B).\n"
                "• Same batches on a local RTX 5070 (partial run) vs H100:\n"
                f"  mean |loss diff| {(audit.get('cross_hardware_parity_M1_oct_nanachi') or {}).get('mean_abs_loss_diff', float('nan')):.5f} over {(audit.get('cross_hardware_parity_M1_oct_nanachi') or {}).get('n_common_steps', 0)} steps.\n\n"
                f"• First live probe (3 fixed non-identity prompts) at step {min(p_s1_map)}.",
                color="#e2e8f0",
                fontsize=8.4,
                va="top",
                linespacing=1.42,
            )

        fig.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.11)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=115, facecolor=fig.get_facecolor())
        plt.close(fig)
        buf.seek(0)
        img = Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=256)
        frames.append(img)
        durations.append(1700 if cur_step in ((set(p_s2_map) | {s2_max}) if phase == "s2" else set(p_s1_map)) else 850)

    durations[-1] = 2600
    frames[0].save(
        fig_dir / "fig_nanachi_training_progression.gif",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


HF_COLLECTION = "BurnyCoder/llm-personas-6b1c247371b3962897e6536a"
REPO_URL = "github.com/BurnyCoder/training-persona-into-llm"


def _stage1_loss_axes(ax: Any, results_dir: Path, legend_kw: dict[str, Any], lw: float = 1.8) -> None:
    """Stage-1 (DPO + 0.5xNLL) loss of the four published adapters: one objective, one axis."""
    from src.reporting.audit_views import COLORS, PUBLISHED, RUN_DISPLAY
    from src.eval.audit_analysis import LIVE_RUN_FILES, read_jsonl, split_live_rows

    ymax = 0.0
    for lab in PUBLISHED:
        s1 = split_live_rows(read_jsonl(results_dir / "live" / LIVE_RUN_FILES[lab]))["s1"]
        if s1:
            ax.plot([r["step"] for r in s1], [r["loss"] for r in s1], color=COLORS[lab], lw=lw, label=f"{RUN_DISPLAY[lab]['persona']}, {'abliterated' if 'abliterated' in lab else 'stock'} base ({len(s1)} steps)")
            ymax = max(ymax, max(r["loss"] for r in s1))
    ax.set_ylim(0, ymax * 1.1 if ymax else 1)
    ax.legend(**legend_kw)


def plot_twitter_and_poster_summaries(
    results: list[dict[str, Any]],
    fig_dir: Path,
    bundle: dict[str, Any],
    stylo_val: dict[str, Any],
    results_dir: Path,
    repo_counts: dict[str, Any] | None = None,
) -> None:
    """
    X/Twitter 16:9 summary card and NeurIPS-style poster, every number read from results files.

    Local explanation:
        Highlights come from `audit_views.findings_lines` (training telemetry + CPU audit) until formal
        evaluations exist, in which case the top formal results are listed instead. Embedded plots use
        one quantity per axis: Stage-1 loss of the four published adapters, and ROC-AUC of the classifiers.
    """
    from src.reporting.audit_views import findings_lines, report_date

    repo_counts = repo_counts or _count_repo_verification_artifacts()
    n_tests, n_reviews = int(repo_counts.get("n_tests", 0)), int(repo_counts.get("n_reviews", 0))
    date = report_date(bundle)
    dm = bundle["audit"].get("data_manifest", {})
    if results:
        top_lines = [
            f"* {r['eval_tag']}: rubric {_safe_mean(r.get('rubric_general', {}).get('rubric_mean_5dim')):.2f}/5 | AI-break {100.0 * _safe_mean(r.get('ai_break_rate_general'), 0.0):.1f}%"
            for r in results[:6]
        ]
    else:
        top_lines = findings_lines(bundle, stylo_val)
    body_text = "\n".join(textwrap.fill(line, 84, subsequent_indent="    ") for line in top_lines)

    # === 1. X / Twitter 16:9 summary card ===
    fig = plt.figure(figsize=(13.6, 7.65), dpi=200)
    fig.patch.set_facecolor("#120924")
    ax_bg = fig.add_axes([0, 0, 1, 1])
    ax_bg.axis("off")
    ax_bg.add_patch(mpatches.Rectangle((0.0, 0.965), 1.0, 0.035, facecolor="#ec4899"))
    ax_bg.text(0.035, 0.915, "Training personas into Qwen3.5-4B without a system prompt (preliminary)", fontsize=19.0, fontweight="bold", color="#ff63b1", va="top")
    ax_bg.text(0.035, 0.848, "Open Character Training (OCT) on 2 personas (Pinkie Pie, Nanachi) x 2 bases (stock, abliterated), seed 42.  OPCD, Prompt Baking, Persona Vectors: planned.", fontsize=9.6, color="#e2e8f0", va="top")
    pills = [
        (0.035, "Base: Qwen/Qwen3.5-4B (24 Gated DeltaNet + 8 full-attention layers), 4-bit NF4 QLoRA", "#1e3a8a", "#38bdf8"),
        (0.535, "Teacher: qwen/qwen4-35b-a3b + persona prompt", "#064e3b", "#34d399"),
        (0.775, f"{n_tests} unit-test functions | {n_reviews} self-reviews", "#581c87", "#e879f9"),
    ]
    for px, label, fc, ec in pills:
        ax_bg.text(px, 0.788, label, fontsize=7.8, fontweight="bold", color="#f8fafc", va="top", bbox=dict(boxstyle="round,pad=0.33", fc=fc, ec=ec, lw=1.2))
    ax_bg.add_patch(mpatches.FancyBboxPatch((0.035, 0.110), 0.565, 0.620, boxstyle="round,pad=0.014", facecolor="#1d1136", edgecolor="#6d28d9", lw=1.6))
    ax_bg.text(0.050, 0.710, "What worked [+], what did not [-], what is open [?]", fontsize=11.4, fontweight="bold", color="#facc15", va="top")
    ax_bg.text(0.050, 0.655, body_text, fontsize=9.6, color="#f8fafc", va="top", family="monospace", linespacing=1.55)

    ax_plot = fig.add_axes([0.665, 0.225, 0.305, 0.475])
    ax_plot.set_facecolor("#1d1136")
    ax_plot.tick_params(colors="#cbd5e1", labelsize=8.3)
    for side in ("bottom", "left"):
        ax_plot.spines[side].set_color("#6d28d9")
    ax_plot.grid(alpha=0.22, color="#94a3b8")
    _stage1_loss_axes(ax_plot, results_dir, dict(fontsize=7.0, facecolor="#120924", edgecolor="#6d28d9", labelcolor="#f8fafc", loc="upper right"))
    ax_plot.set_xlabel("Stage-1 optimizer step", color="#cbd5e1", fontsize=8.2)
    ax_plot.set_ylabel("DPO + 0.5xNLL loss", color="#cbd5e1", fontsize=8.2)
    ax_plot.set_title("Stage-1 loss, 4 published adapters", color="#38bdf8", fontsize=9.6, fontweight="bold")
    ax_bg.text(0.640, 0.150, "Not yet run: preregistered Gemma-4 judge evaluation,\ncapability guardrail, baselines, controls, ablations, extra seeds.", fontsize=8.0, color="#fca5a5", va="top", linespacing=1.35)
    ax_bg.text(0.035, 0.042, f'Libor "Burny" Burian (Hypercurious Lab)  |  {date}  |  {REPO_URL}', fontsize=9.2, color="#cbd5e1")
    fig.savefig(fig_dir / "fig_twitter_summary.png", dpi=200, facecolor="#120924")
    plt.close(fig)

    # === 2. NeurIPS-style poster overview ===
    fig = plt.figure(figsize=(16.0, 10.2), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.add_patch(mpatches.Rectangle((0.0, 0.875), 1.0, 0.125, facecolor="#4c1d95"))
    ax.add_patch(mpatches.Rectangle((0.0, 0.868), 1.0, 0.007, facecolor="#ec4899"))
    ax.text(0.50, 0.955, "System-Prompt-Free Persona Training in a Hybrid Linear/Full-Attention LLM (Preliminary)", ha="center", va="center", fontsize=18.5, fontweight="bold", color="#ffffff")
    ax.text(0.50, 0.905, f'Libor "Burny" Burian  •  Hypercurious Lab (burian.lib@gmail.com)  •  {date}  •  Qwen/Qwen3.5-4B', ha="center", va="center", fontsize=10.5, color="#fbcfe8")
    eps = dm.get("mlp_episodes_by_split", {})
    panels = [
        (0.025, "1. Question & Hypotheses (H1–H6, preregistered)",
         "• Can a persona be trained into the weights so the model\n"
         "  stays in character with NO system prompt?\n"
         "• Personas: Pinkie Pie (MLP:FiM, constitution + canon RAG)\n"
         "  and Nanachi (Made in Abyss, constitution only).\n"
         "• Primary endpoint (not yet run): blind A/B win rate\n"
         "  W >= 0.45 vs the system-prompted base (B1), plus a\n"
         "  capability guardrail (>= -5 pp vs the base B0).\n"
         "• Status: H1–H6 untested; this poster reports training\n"
         "  telemetry, live probes and a CPU audit only.",
         "#fdf2f8", "#db2777", "#9d174d"),
        (0.351, "2. Methods on hybrid Qwen3.5-4B",
         "• 32 text layers: 24 Gated DeltaNet + 8 full attention.\n"
         "• Student: 4-bit NF4 QLoRA (r=16, alpha=32), no system prompt\n"
         "  in Stage 1, probes or eval (asserted in code).\n"
         "• Trained: OCT = Stage-1 DPO (beta=0.1) + 0.5xNLL on\n"
         "  teacher-vs-base pairs, then Stage-2 introspective SFT.\n"
         "• Planned: OPCD (on-policy top-k reverse KL), Prompt\n"
         "  Baking (forward KL), Persona Vectors (steering).\n"
         "• Planned baselines/controls/ablations:\n"
         "  B0–B4, C0–C1, A1–A7, A6b, A7b.",
         "#eff6ff", "#2563eb", "#1d4ed8"),
        (0.677, "3. Evaluation design & checks",
         "• Judge (planned): google/gemma-4-E4B-it, a different\n"
         "  model family from the Qwen student; A/B order swapped.\n"
         f"• Data: {dm.get('mlp_total_episodes', '?')} MLP episodes split by episode\n"
         f"  ({'/'.join(str(v) for v in eps.values())} train/val/test); prompt pools\n"
         "  deduplicated across splits (TF-IDF cosine < 0.80).\n"
         "• Non-LLM checks: regex AI-break, stylometric heads\n"
         "  (one fails its AUC gate, one is not persona-specific).\n"
         f"• {n_reviews} self-reviews; {n_tests} unit-test functions.",
         "#f0fdf4", "#16a34a", "#15803d"),
    ]
    for x, title, content, fc, ec, tc in panels:
        y, w, h = 0.475, 0.298, 0.365
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008", facecolor=fc, edgecolor=ec, lw=1.7))
        ax.text(x + 0.012, y + h - 0.020, title, fontsize=10.8, fontweight="bold", color=tc, va="top")
        ax.text(x + 0.012, y + h - 0.066, content, fontsize=10.2, color="#1f2937", va="top", linespacing=1.55)
    ax.add_patch(mpatches.FancyBboxPatch((0.025, 0.045), 0.950, 0.400, boxstyle="round,pad=0.012", facecolor="#faf5ff", edgecolor="#7c3aed", lw=1.7))
    ax.text(0.040, 0.425, "4. Preliminary results (training telemetry, 3-prompt live probes, CPU audit; no formal evaluation yet)", fontsize=11.2, fontweight="bold", color="#5b21b6", va="top")
    ax.text(0.040, 0.378, "\n".join(textwrap.fill(line, 66, subsequent_indent="    ") for line in top_lines), fontsize=8.7, color="#111827", va="top", family="monospace", linespacing=1.42)

    ax_p1 = fig.add_axes([0.575, 0.085, 0.180, 0.275])
    _stage1_loss_axes(ax_p1, results_dir, dict(fontsize=6.3, loc="upper right"), lw=1.5)
    ax_p1.set_title("Stage-1 loss (DPO + 0.5xNLL)", fontsize=9.0, fontweight="bold", color="#4c1d95")
    ax_p1.set_xlabel("Stage-1 step", fontsize=7.8)
    ax_p1.set_ylabel("Loss", fontsize=7.8)
    ax_p1.tick_params(labelsize=7.5)
    ax_p1.grid(alpha=0.25)

    ax_p2 = fig.add_axes([0.790, 0.085, 0.175, 0.275])
    win = bundle["audit"].get("stylometric_validity", {}).get("windowed_head_on_mane6_test", {})
    if stylo_val:
        vals = [stylo_val["pinkie_vs_mane6_test"]["pinkie_ovr_roc_auc"], stylo_val["pinkie_vs_assistant_windowed_test"]["roc_auc"], win.get("auc_positive_vs_rest", float("nan"))]
        lbls = ["6-class head\nPinkie vs\nponies", "windowed head\nPinkie vs Qwen\ntext (optimistic*)", "windowed head\nPinkie vs\nponies"]
        bars = ax_p2.bar(range(3), vals, color=["#f97316", "#6ee7b7", "#10b981"], edgecolor="#1e293b", width=0.55)
        ax_p2.axhline(0.80, color="#ef4444", ls="--", lw=1.2, label="prereg. gate 0.80")
        ax_p2.axhline(0.5, color="#64748b", ls=":", lw=1.1, label="chance 0.5")
        for rect, val in zip(bars, vals):
            ax_p2.text(rect.get_x() + rect.get_width() / 2, val / 2, f"{val:.3f}", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0f172a")
        ax_p2.set_ylim(0, 1.15)
        ax_p2.set_xticks(range(3))
        ax_p2.set_xticklabels(lbls, fontsize=6.6)
        ax_p2.set_ylabel("ROC-AUC (held-out)", fontsize=7.8)
        ax_p2.set_title("Classifier validity", fontsize=9.0, fontweight="bold", color="#4c1d95")
        ax_p2.tick_params(labelsize=7.2)
        ax_p2.grid(axis="y", alpha=0.25)
        ax_p2.legend(fontsize=6.0, loc="upper right")
        ax_p2.text(0.02, 0.98, "*windows split by window,\n not by source response", transform=ax_p2.transAxes, fontsize=6.0, color="#475569", va="top")
    ax.text(0.50, 0.018, f"Code & artifacts: https://{REPO_URL}  |  HF collection: {HF_COLLECTION}", ha="center", va="center", fontsize=8.6, color="#475569")
    fig.savefig(fig_dir / "fig_neurips_poster.png", dpi=200, facecolor="#ffffff")
    plt.close(fig)


# Files whose `<!-- BEGIN AUTO:<key> -->` blocks are regenerated (README + docs + reports).
AUTO_SYNC_FILES = ("README.md", "docs/audit.md", "docs/methodology.md", "reports/summary.md", "reports/experiments/experiments.md", "reports/runs.md", "reports/progress.md")


def build_all_reports() -> dict[str, Any]:
    """Single-command CPU builder: every table, figure, GIF, synced Markdown block, paper macro and Pages JSON."""
    from src.reporting import audit_views as av

    paths = load_env_and_paths(create_storage_dirs=False)
    results = _load_all_results(paths.results_dir)
    live_curves = _load_live_curves(paths.live_dir)
    stylo_val = _load_optional_json(paths.results_dir / "stylometric_clf_validation.json")
    samples = _load_optional_json(paths.results_dir / "samples" / "preliminary_samples.json")
    bundle = av.load_bundle(paths.results_dir)
    if not bundle:
        raise FileNotFoundError("results/audit_cpu_analysis.json missing: run `uv run python -m src.pipeline audit-cpu` first.")
    oct_series = _extract_oct_stage_series(live_curves)
    nanachi_series = _extract_nanachi_stage_series(live_curves, "M1_oct_nanachi_seed42")
    repo_counts = _count_repo_verification_artifacts(PROJECT_ROOT)

    fig_dir = REPORTS_DIR / "figures"
    gen_dir = REPORTS_DIR / "generated"
    for d in (fig_dir, gen_dir, DOCS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Tables (Markdown + LaTeX macros), each also written to reports/generated/ for reuse.
    generate_markdown_and_latex_tables(results, gen_dir)
    blocks = {
        "status": av.status_markdown(bundle, repo_counts, HF_COLLECTION),
        "data_summary": av.data_summary_markdown(bundle),
        "preliminary_telemetry": av.telemetry_markdown(bundle),
        "side_by_side_comparison": av.side_by_side_markdown(bundle, stylo_val),
        "audit_findings": av.audit_findings_markdown(bundle, stylo_val),
        "identity_spot_checks": av.identity_spot_checks_markdown(samples, bundle),
        "live_excerpts_pinkie": av.live_excerpts_markdown(paths.results_dir, ["M1_oct_v2", "M1_oct_abliterated"]),
        "live_excerpts_nanachi": av.live_excerpts_markdown(paths.results_dir, ["M1_oct_nanachi", "M1_oct_nanachi_abliterated"]),
        "b0_b1_excerpts": av.b0_b1_excerpts_markdown(samples),
        "stress_excerpts": av.stress_excerpts_markdown(samples, bundle),
    }
    for key, body in blocks.items():
        (gen_dir / f"{key}.md").write_text(body, encoding="utf-8")
    (gen_dir / "paper_numbers.tex").write_text(av.paper_macros(bundle, stylo_val), encoding="utf-8")
    (gen_dir / "paper_examples.tex").write_text(av.paper_examples_tex(paths.results_dir, samples, bundle), encoding="utf-8")
    synced = {f: _sync_readme_auto_blocks(PROJECT_ROOT / f, blocks) for f in AUTO_SYNC_FILES}

    # 2. Figures.
    plot_architecture_diagram(fig_dir, bundle["audit"].get("data_manifest"))
    plot_main_results(results, fig_dir)
    plot_multiturn_and_persona_vectors(results, fig_dir)
    av.plot_training_curves(paths.results_dir, fig_dir)
    av.plot_audit_figure(bundle, paths.results_dir, fig_dir)
    av.plot_stylometric_calibration(stylo_val, bundle, fig_dir)
    plot_v0_vs_v1_diagnostics(oct_series, fig_dir)
    plot_output_comparison(samples, fig_dir)
    plot_nanachi_output_comparison(nanachi_series, fig_dir)
    plot_training_progression_gif(oct_series, fig_dir)
    plot_nanachi_training_progression_gif(nanachi_series, fig_dir, bundle["audit"])
    plot_twitter_and_poster_summaries(results, fig_dir, bundle, stylo_val, paths.results_dir, repo_counts=repo_counts)

    # 3. JSON bundle powering the GitHub Pages explorer (`docs/index.html`).
    site_bundle = {
        "n_completed_evals": len(results),
        "results": results,
        "stylometric_clf_validation": stylo_val,
        "audit": bundle["audit"],
        "run_meta": bundle["run_meta"],
        "repo_counts": repo_counts,
        "report_date": av.report_date(bundle),
        "findings_lines": av.findings_lines(bundle, stylo_val),
        "live_curves": {k: [{kk: vv for kk, vv in pt.items() if kk != "samples"} for pt in _dedupe_step_rows(pts)] for k, pts in live_curves.items()},
        # Which curves belong to published adapters and which objective each optimized (from config labels and
        # the audit), so the Pages charts do not infer either from file names.
        "published_adapters": av.PUBLISHED,
        "curve_info": {
            av.LIVE_RUN_FILES[lab].removesuffix(".jsonl"): {
                "run": lab,
                "name": av.RUN_DISPLAY[lab]["name"].replace("`", ""),
                "objective": av.RUN_DISPLAY[lab]["objective"],
                "status": av.RUN_DISPLAY[lab]["status"],
                "published": lab in av.PUBLISHED,
                "pairs_per_logged_step": bundle["audit"]["runs"][lab]["dpo_saturation"].get("pairs_per_logged_step"),
            }
            for lab in av.LIVE_RUN_FILES
        },
    }
    (DOCS_DIR / "data.json").write_text(json.dumps(site_bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    paper_pdf = compile_paper(av.report_date(bundle))
    return {
        "paper_pdf": paper_pdf,
        "n_results": len(results),
        "n_live_curves": len(live_curves),
        "repo_counts": repo_counts,
        "synced_readme_blocks": synced["README.md"],
        "synced_blocks_by_file": synced,
        "fig_dir": str(fig_dir),
        "generated_figures": sorted(q.name for q in fig_dir.iterdir() if q.is_file()),
    }


def compile_paper(report_date: str) -> str | None:
    """
    Compile reports/paper/paper.tex (which \\input's the generated macros and examples) to reports/paper.pdf.

    Runs pdflatex twice so cross-references resolve; returns None when pdflatex is not installed, so
    `build_all` still works on machines without LaTeX (the committed PDF then stays as it was).
    SOURCE_DATE_EPOCH (https://reproducible-builds.org/specs/source-date-epoch/) + FORCE_SOURCE_DATE (pdfTeX)
    pin the embedded dates and /ID to the data date, so rebuilding unchanged inputs gives an identical PDF.
    """
    tex = REPORTS_DIR / "paper" / "paper.tex"
    if not (tex.exists() and shutil.which("pdflatex")):
        return None
    epoch = str(int(datetime.strptime(report_date, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()))
    env = {**os.environ, "SOURCE_DATE_EPOCH": epoch, "FORCE_SOURCE_DATE": "1"}
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name], cwd=tex.parent, env=env, check=True, capture_output=True)
    shutil.copyfile(tex.with_suffix(".pdf"), REPORTS_DIR / "paper.pdf")
    return str(REPORTS_DIR / "paper.pdf")


if __name__ == "__main__":
    summary = build_all_reports()
    print(json.dumps(summary, indent=2))
