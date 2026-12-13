"""
Single-command reproducible reporting engine (`uv run python -m src.reporting.build_all`).

Global context:
    Enforces Invariant #4 ("No Hand-Typed Numbers"): reads ONLY `results/*.json` and
    `results/live/*.jsonl` and regenerates:
      1. `reports/generated/summary_table.md` and `reports/generated/summary_table.tex`
      2. Publication-grade matplotlib figures (95% CI error bars, zero-anchored axes, no graph crimes):
         - `reports/figures/fig1_main_comparison.png` (Persona Rubric + Blind Win vs B1 + Capability Avg)
         - `reports/figures/fig2_pareto_frontier.png` (Persona Fidelity vs Capability Retention Guardrail)
         - `reports/figures/fig3_multiturn_persistence.png` (Turn 1..6 stability curves)
         - `reports/figures/fig4_persona_vector_layers.png` (32-layer Gated DeltaNet vs Full-Attn heatmap)
         - `reports/figures/fig5_training_curves.png` (Live Loss/KL training trajectories)
         - `reports/figures/fig_architecture.png` (AI/ML paper architecture diagram)
         - `reports/figures/fig_twitter_summary.png` (Single-image X/Twitter paper summary)
         - `reports/figures/fig_neurips_poster.png` (NeurIPS conference poster overview diagram)
      3. `docs/data.json` powering the interactive GitHub Pages explorer (`docs/index.html`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from src.utils.config import DOCS_DIR, REPORTS_DIR, load_env_and_paths


def _load_all_results(results_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in sorted(results_dir.glob("*.json")):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(obj, dict) and "eval_tag" in obj:
                rows.append(obj)
        except Exception:
            continue
    return rows


def _load_live_curves(live_dir: Path) -> dict[str, list[dict[str, Any]]]:
    curves: dict[str, list[dict[str, Any]]] = {}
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


def plot_architecture_diagram(fig_dir: Path) -> None:
    """Render an AI/ML paper-style architecture diagram for `Qwen/Qwen3.5-4B` shared-base training."""
    fig, ax = plt.subplots(figsize=(13, 6.2), dpi=220)
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6.5)
    ax.axis("off")
    ax.set_facecolor("#ffffff")
    fig.patch.set_facecolor("#ffffff")

    def box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str) -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12", facecolor=fc, edgecolor=ec, linewidth=2.0
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="top", fontsize=9.8, fontweight="bold", color="#111827")
        ax.text(x + w / 2, y + h / 2 - 0.18, body, ha="center", va="center", fontsize=8.3, color="#1f2937")

    ax.text(
        6.5, 6.22,
        "System-Prompt-Free Pinkie Pie Persona Internalization Architecture (Qwen/Qwen3.5-4B, Single 8 GB GPU)",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color="#581c87",
    )

    box(0.3, 4.0, 2.7, 1.7, "1. Leak-Free Data", "MLP:FiM (197 eps, 80/10/10)\nTrain-only Canon RAG\nDolly-15k + Trait Prompts\nCosine dedup < 0.80", "#fce7f3", "#db2777")
    box(0.3, 1.4, 2.7, 1.9, "2. Pinkie Constitution", "Helpful Fourth-Wall Policy\n7 Canonical Traits\n10 OCT Reflection Prompts\nMirror-Pool Self-Chat", "#ede9fe", "#7c3aed")

    box(3.7, 3.8, 3.8, 1.9, "3. Frozen Teacher Mode", "model.disable_adapter()\n[System: Constitution + Top-3 Canon]\n+ [User Prompt]\nZero Extra Model VRAM!", "#dbeafe", "#2563eb")
    box(3.7, 1.2, 3.8, 2.1, "4. Trainable Student (QLoRA)", "Qwen/Qwen3.5-4B (NF4, bf16)\n24 Gated DeltaNet + 8 Full-Attn\nVisual Tower Frozen (0 params)\nInput: User ONLY (0 Sys Prompt!)", "#dcfce7", "#16a34a")

    box(8.2, 3.8, 4.4, 1.9, "5. Internalization Objectives", "M1 OCT: DPO (b=0.1)+NLL (a=0.1) + SFT\nM2 OPCD: On-Policy Merged Top-256 Rev-KL\nM3 Baking: Off-Policy Fwd-KL + Pursuit\nB2: 32-Layer Persona Vector Steering", "#fef3c7", "#d97706")
    box(8.2, 1.2, 4.4, 2.1, "6. Anti-Circularity Eval Suite", "Judge: google/gemma-4-E4B-it (1-tok LP)\nBlind Swapped A/B vs B1 Oracle\nMane-6 & Windowed Stylometric Clf\nGSM8K / MMLU / IFEval (Delta >= -5pp)", "#f3e8ff", "#9333ea")

    arrow_kw = dict(arrowstyle="->,head_width=0.25,head_length=0.35", lw=1.8, color="#374151")
    ax.annotate("", xy=(3.65, 4.75), xytext=(3.05, 4.85), arrowprops=arrow_kw)
    ax.annotate("", xy=(3.65, 4.45), xytext=(3.05, 2.7), arrowprops=arrow_kw)
    ax.annotate("", xy=(3.65, 2.25), xytext=(3.05, 4.35), arrowprops=arrow_kw)
    ax.annotate("", xy=(8.15, 4.75), xytext=(7.55, 4.75), arrowprops=arrow_kw)
    ax.annotate("", xy=(8.15, 4.45), xytext=(7.55, 2.55), arrowprops=arrow_kw)
    ax.annotate("", xy=(10.4, 3.35), xytext=(10.4, 3.78), arrowprops=arrow_kw)
    ax.annotate("", xy=(8.15, 2.25), xytext=(7.55, 2.25), arrowprops=arrow_kw)

    ax.text(6.5, 0.45, "Shared 4-bit NF4 base toggled via PEFT disable_adapter()  |  Exact shifted logits [:, -R-1:-1]  |  1-offset hidden_states[l] <-> layers[l-1]",
            ha="center", va="center", fontsize=8.8, style="italic", color="#4b5563")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_architecture.png", dpi=220)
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
    ax1.set_title("Zero-System-Prompt Pinkie Persona Score (95% CI)")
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
    # Fig 3: Multi-Turn Persistence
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

    # Fig 4: 32-Layer Persona Vector Alignment (Gated DeltaNet vs Full Attention)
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
            rotation=65, fontsize=7.5,
        )
        ax.set_xlabel("Qwen/Qwen3.5-4B Hidden Layer (* = Full Attention; unmarked = Gated DeltaNet)")
        ax.set_title("Residual-Stream Alignment with Pinkie Pie Persona Vector Across 32 Hybrid Layers")
        fig.colorbar(im, ax=ax, label="Mean Cosine Similarity")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig4_persona_vector_layers.png", dpi=200)
        plt.close(fig)


def plot_training_curves(live_curves: dict[str, list[dict[str, Any]]], fig_dir: Path) -> None:
    """Plot training loss / KL convergence curves from `results/live/*.jsonl`."""
    if not live_curves:
        return
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=200)
    for name, pts in live_curves.items():
        steps = [p["step"] for p in pts if any(k in p for k in ("kl_loss", "forward_kl", "loss"))]
        vals = [
            p.get("kl_loss", p.get("forward_kl", p.get("loss")))
            for p in pts
            if any(k in p for k in ("kl_loss", "forward_kl", "loss"))
        ]
        if steps:
            ax.plot(steps, vals, linewidth=1.8, label=name)
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Training Loss / Token KL")
    ax.set_title("Training Convergence Curves Across Methods")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_training_curves.png", dpi=200)
    plt.close(fig)


def plot_twitter_and_poster_summaries(results: list[dict[str, Any]], fig_dir: Path) -> None:
    """Generate clean X/Twitter 16:9 paper summary card and NeurIPS poster visual overview."""
    top_lines = []
    for r in sorted(
        results,
        key=lambda x: _safe_mean(x.get("rubric_general", {}).get("rubric_mean_5dim"), -1.0),
        reverse=True,
    )[:6]:
        rub = _safe_mean(r.get("rubric_general", {}).get("rubric_mean_5dim"))
        cap = r.get("capabilities", {}).get("mean_capability_pct", float("nan"))
        brk = 100.0 * _safe_mean(r.get("ai_break_rate_general"), 0.0)
        top_lines.append(f"• {r['eval_tag']}: Rubric {rub:.2f}/5 | Cap {cap:.1f}% | AI-Break {brk:.1f}%")

    body_text = "\n".join(top_lines) if top_lines else "• Awaiting completed runs (M1_oct & M2_opcd running first!)"

    # 1. X / Twitter 16:9 summary card
    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=200)
    ax.axis("off")
    fig.patch.set_facecolor("#160b29")
    ax.text(0.05, 0.90, "Baking Pinkie Pie Into Qwen3.5-4B — ZERO System Prompt!", fontsize=20, fontweight="bold", color="#ff63b1")
    ax.text(0.05, 0.82, "Controlled Benchmark: Open Character Training (OCT) vs. OPCD vs. Prompt Baking vs. Persona Vectors", fontsize=11.5, color="#e2e8f0")
    ax.text(0.05, 0.72, "Setup: Qwen/Qwen3.5-4B (24 Gated DeltaNet + 8 Full-Attn, 4-bit QLoRA) | Judge: google/gemma-4-E4B-it | 8 GB RTX 5070", fontsize=10, color="#38bdf8")
    ax.text(0.05, 0.62, "Key Empirical Results (Auto-Generated from results/*.json):", fontsize=13, fontweight="bold", color="#facc15")
    ax.text(0.06, 0.54, body_text, fontsize=11, color="#f8fafc", va="top", family="monospace")
    ax.text(0.05, 0.08, "Libor 'Burny' Burian (Hypercurious Lab)  |  github.com/BurnyCoder/training-persona-into-llm", fontsize=10, color="#cbd5e1")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_twitter_summary.png", dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2. NeurIPS Conference Poster visual summary
    fig, ax = plt.subplots(figsize=(14, 9), dpi=200)
    ax.axis("off")
    fig.patch.set_facecolor("#ffffff")
    ax.add_patch(mpatches.Rectangle((0.0, 0.87), 1.0, 0.13, facecolor="#4c1d95"))
    ax.text(0.5, 0.945, "System-Prompt-Free Persona Internalization in Hybrid Linear/Full-Attention LLMs", ha="center", va="center", fontsize=17, fontweight="bold", color="#ffffff")
    ax.text(0.5, 0.895, "Libor 'Burny' Burian — Hypercurious Lab (burian.lib@gmail.com) — Qwen/Qwen3.5-4B & Gemma-4-E4B-it", ha="center", va="center", fontsize=10.5, color="#fbcfe8")

    panels = [
        (0.03, 0.45, 0.30, 0.38, "1. Motivation & Hypotheses",
         "• Eliminate system-prompt overhead, drift,\n  and override fragility.\n• Keep Helpful Fourth-Wall Pinkie accurate\n  on GSM8K, MMLU & IFEval (Delta >= -5pp).\n• Test H1-H6 across OCT, OPCD, Prompt\n  Baking, Persona Vectors & 7 ablations."),
        (0.35, 0.45, 0.30, 0.38, "2. Shared-Base Methods",
         "• M1 OCT: DPO (b=0.1)+NLL (a=0.1) +\n  Introspective Mirror-Pool SFT.\n• M2 OPCD: On-Policy Merged Top-256\n  Reverse KL via disable_adapter().\n• M3 Prompt Baking: Forward KL + Pursuit.\n• Hybrid LoRA: 24 DeltaNet + 8 Full-Attn."),
        (0.67, 0.45, 0.30, 0.38, "3. Anti-Circularity Evaluation",
         "• Independent google/gemma-4-E4B-it judge\n  (1-token logprob + exact A/B swap).\n• Gemma-4-E2B-it calibration (kappa/rho).\n• Dual episode-held-out stylometric clf.\n• 6-turn slope, OCT prefill recovery,\n  adversarial overrides & Persona Vectors."),
        (0.03, 0.05, 0.94, 0.36, "4. Live Regenerated Empirical Highlights (from results/*.json)", body_text),
    ]
    for x, y, w, h, title, content in panels:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015", facecolor="#faf5ff", edgecolor="#9333ea", lw=1.6))
        ax.text(x + 0.015, y + h - 0.03, title, fontsize=11.5, fontweight="bold", color="#6b21a8", va="top")
        ax.text(x + 0.015, y + h - 0.085, content, fontsize=9.5, color="#1f2937", va="top", family="monospace" if "Empirical" in title else "sans-serif")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_neurips_poster.png", dpi=200)
    plt.close(fig)


def build_all_reports() -> dict[str, Any]:
    """Master single-command builder regenerating every table, figure, and GitHub Pages JSON."""
    paths = load_env_and_paths()
    results = _load_all_results(paths.results_dir)
    live_curves = _load_live_curves(paths.live_dir)

    fig_dir = REPORTS_DIR / "figures"
    gen_dir = REPORTS_DIR / "generated"
    fig_dir.mkdir(parents=True, exist_ok=True)
    gen_dir.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    generate_markdown_and_latex_tables(results, gen_dir)
    plot_architecture_diagram(fig_dir)
    plot_main_results(results, fig_dir)
    plot_multiturn_and_persona_vectors(results, fig_dir)
    plot_training_curves(live_curves, fig_dir)
    plot_twitter_and_poster_summaries(results, fig_dir)

    # Export clean JSON bundle powering GitHub Pages interactive website (`docs/index.html`).
    site_bundle = {
        "n_completed_evals": len(results),
        "results": results,
        "live_curves": {
            k: [
                {kk: vv for kk, vv in pt.items() if kk != "samples"}
                for pt in pts
            ]
            for k, pts in live_curves.items()
        },
    }
    (DOCS_DIR / "data.json").write_text(json.dumps(site_bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"n_results": len(results), "n_live_curves": len(live_curves), "fig_dir": str(fig_dir)}


if __name__ == "__main__":
    summary = build_all_reports()
    print(json.dumps(summary, indent=2))
