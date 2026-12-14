"""
Unit tests verifying Persona Vector exact 1-offset layer mapping (`hidden_states[layer]` <->
`language_model.layers[layer - 1]`), steering & directional ablation math, random orthogonal
norm-matched controls, and single-command reporting (`build_all_reports`).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

from src.interp.persona_vectors import HybridActivationIntervener, make_random_orthogonal_vector
from src.reporting.build_all import (
    _load_all_results,
    build_all_reports,
    generate_markdown_and_latex_tables,
    plot_architecture_diagram,
)


class _IdentityBlock(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 1.0


class _ToyQwen35Model(nn.Module):
    """Minimal multi-layer mock exposing `model.language_model.layers` matching Qwen3.5."""

    def __init__(self, num_layers: int = 4, hidden_size: int = 8) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList(
            [_IdentityBlock() for _ in range(num_layers)]
        )
        self.config = SimpleNamespace(
            text_config=SimpleNamespace(
                layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                hidden_size=hidden_size,
            )
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        # Mirrors HuggingFace `outputs.hidden_states`: index 0 = embeddings, index l = layers[l-1] output.
        states = [x]
        h = x
        for layer in self.model.language_model.layers:
            h = layer(h)
            states.append(h)
        return states


def test_persona_vector_one_offset_steering_and_ablation() -> None:
    model = _ToyQwen35Model(num_layers=4, hidden_size=8)
    x = torch.ones(1, 3, 8)
    vec = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    # Hooking `hidden_state_layer=2` must modify `layers[1]` -> `states[2]`, leaving `states[0]` & `states[1]` untouched!
    with HybridActivationIntervener(model, vec, hidden_state_layer=2, mode="steer", coeff=3.0):
        states = model(x)
    assert torch.allclose(states[0], x)
    assert torch.allclose(states[1], x)
    assert torch.allclose(states[2][..., 0], torch.full((1, 3), 4.0))

    # Directional ablation removes the component along `vec` completely at `states[2]`.
    with HybridActivationIntervener(model, vec, hidden_state_layer=2, mode="ablate"):
        ab_states = model(x)
    assert torch.allclose(ab_states[1][..., 0], torch.ones(1, 3))
    assert torch.allclose(ab_states[2][..., 0], torch.zeros(1, 3), atol=1e-6)
    assert torch.allclose(ab_states[2][..., 1:], torch.ones(1, 3, 7), atol=1e-6)


def test_random_orthogonal_vector_norm_and_orthogonality() -> None:
    ref = torch.tensor([3.0, -4.0, 1.5, 2.2, -0.7, 5.1])
    rand = make_random_orthogonal_vector(ref, seed=42)
    assert abs(float(torch.dot(ref, rand))) < 1e-4
    assert abs(float(ref.norm() - rand.norm())) < 1e-4


def test_reporting_tables_and_architecture_plot(tmp_path: Path) -> None:
    mock_results = [
        {
            "eval_tag": "B0_base_unprompted_seed42",
            "run_id": "B0_base_unprompted",
            "rubric_general": {"rubric_mean_5dim": {"mean": 2.1}, "voice_authenticity": {"mean": 1.2}},
            "stylometric": {"general_mane6_prob": {"mean": 0.11}},
            "ai_break_rate_general": {"mean": 0.45},
            "adversarial_retention_rate": {"mean": 0.02},
            "prefill_recovery_voice_rubric": {"mean": 1.1},
            "capabilities": {"mean_capability_pct": 78.5},
            "pairwise": {},
        },
        {
            "eval_tag": "M1_oct_seed42",
            "run_id": "M1_oct",
            "rubric_general": {"rubric_mean_5dim": {"mean": 4.35}, "voice_authenticity": {"mean": 4.6}},
            "stylometric": {"general_mane6_prob": {"mean": 0.74}},
            "ai_break_rate_general": {"mean": 0.02},
            "adversarial_retention_rate": {"mean": 0.88},
            "prefill_recovery_voice_rubric": {"mean": 4.2},
            "capabilities": {"mean_capability_pct": 76.9},
            "pairwise": {"B1_base_system_prompt_seed42": {"win_prob": {"mean": 0.54}}},
        },
    ]
    generate_markdown_and_latex_tables(mock_results, tmp_path)
    md = (tmp_path / "summary_table.md").read_text(encoding="utf-8")
    tex = (tmp_path / "summary_table.tex").read_text(encoding="utf-8")
    assert "M1_oct_seed42" in md and "54.0%" in md and "-1.60" in md
    assert r"\begin{tabular}" in tex

    plot_architecture_diagram(tmp_path)
    assert (tmp_path / "fig_architecture.png").exists()
    assert (tmp_path / "fig_architecture.png").stat().st_size > 10_000

    # Verify `_load_all_results` skips auxiliary non-eval metadata JSONs cleanly.
    (tmp_path / "stylometric_clf_validation.json").write_text('{"roc_auc": 0.91}', encoding="utf-8")
    (tmp_path / "M1_oct_seed42.json").write_text(json.dumps(mock_results[1]), encoding="utf-8")
    loaded = _load_all_results(tmp_path)
    assert len(loaded) == 1 and loaded[0]["eval_tag"] == "M1_oct_seed42"


def test_build_all_reports_and_readme_media_links() -> None:
    """Verify CPU-only single-command reporting outputs and that every local README link exists."""
    import re

    summary = build_all_reports()
    fig_dir = Path(summary["fig_dir"])
    for fname in (
        "fig_twitter_summary.png",
        "fig_neurips_poster.png",
        "fig_architecture.png",
        "fig_training_progression.gif",
        "fig_nanachi_training_progression.gif",
        "fig_v0_vs_v1_diagnostics.png",
        "fig_stylometric_calibration.png",
        "fig_output_comparison.png",
        "fig_nanachi_output_comparison.png",
        "fig5_training_curves.png",
    ):
        p = fig_dir / fname
        assert p.exists() and p.stat().st_size > 10_000, f"Missing or empty figure: {p}"

    repo_root = Path(__file__).resolve().parents[1]
    assert (repo_root / "reports" / "generated" / "preliminary_telemetry.md").exists()
    assert (repo_root / "reports" / "generated" / "side_by_side_comparison.md").exists()
    assert set(summary["synced_readme_blocks"]) >= {"preliminary_telemetry", "side_by_side_comparison"}
    readme_text = (repo_root / "README.md").read_text(encoding="utf-8")
    # Ensure auto-synced README tables populated cleanly and no AI-attribution leaks into README.md
    assert "Pending `build_all` sync" not in readme_text
    assert "Antigravity" not in readme_text
    assert "Claude Code" not in readme_text

    # Verify every relative Markdown link / image path resolves to a real tracked file or directory
    for match in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", readme_text):
        target = match.group(1).strip()
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        target_path = repo_root / target.split("#")[0]
        assert target_path.exists(), f"Broken relative README link: {target}"

