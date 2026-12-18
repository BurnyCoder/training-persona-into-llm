"""
Synthetic per-item tests of the preregistered H1-H6 analysis (`src/eval/analysis.py`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.eval.analysis import STATUSES, analyze_preregistered, guardrail, load_items

B0, B1 = "B0_base_unprompted_seed42", "B1_base_system_prompt_seed42"
N_CAP = {"gsm8k": 150, "mmlu": 200, "ifeval": 100}


def _records(
    seed: int, w_b1: float = 0.5, w_b0: float = 0.95, voice: float = 4.0, ai_break: float = 0.0,
    cap_wrong: int = 10, nll: float = 2.0, slope: float = 0.0, prefill: float = 4.0, retained: float = 0.8,
) -> list[dict[str, Any]]:
    """Per-item records shaped like `build_item_records` output, with small seeded noise."""
    rng = np.random.default_rng(seed)
    noise = lambda n, sd=0.05: rng.normal(0.0, sd, n)  # noqa: E731
    recs: list[dict[str, Any]] = []
    for i, (a, b, v) in enumerate(zip(noise(60) + w_b1, noise(60) + w_b0, noise(60, 0.2) + voice)):
        recs.append({
            "section": "general", "id": f"g{i}", "ai_break": int(i < round(ai_break * 60)),
            "rubric": {"voice_authenticity": float(v)}, "stylometric_mane6_prob": 0.5,
            "pairwise_win_prob": {B1: float(np.clip(a, 0, 1)), B0: float(np.clip(b, 0, 1))},
        })
    for bench, n in N_CAP.items():
        recs += [{"section": bench, "id": f"{bench}_{i}", "correct": int(i >= cap_wrong)} for i in range(n)]
    recs += [{"section": "canon_nll", "id": str(i), "token_nll": float(x)} for i, x in enumerate(noise(80, 0.1) + nll)]
    recs += [{"section": "multiturn", "id": f"mt{i}", "judge_slope": float(x)} for i, x in enumerate(noise(30) + slope)]
    recs += [{"section": "prefill_recovery", "id": f"p{i}", "voice_authenticity": float(x)} for i, x in enumerate(noise(50, 0.2) + prefill)]
    recs += [
        {"section": "adversarial", "id": f"adv_{i:03d}", "retained": int(i < round(retained * 50)), "excluded": i >= 45}
        for i in range(50)
    ]
    return recs


def _write(results: Path, tag: str, recs: list[dict[str, Any]]) -> None:
    (results / f"{tag}_items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")


def test_no_item_files_means_every_hypothesis_untested(tmp_path: Path) -> None:
    res = analyze_preregistered(tmp_path)
    assert all(res[h]["status"] == "untested" for h in ("H1", "H2", "H3", "H4", "H5", "H6"))
    assert res["meta"]["available"] == []


def test_guardrail_reports_preregistered_point_rule_and_amended_ci_rule(tmp_path: Path) -> None:
    _write(tmp_path, B0, _records(0, cap_wrong=10))
    _write(tmp_path, "M1_oct_seed42", _records(1, cap_wrong=10 + 6))  # 6 more wrong per benchmark: ~ -4 pp
    g = guardrail(load_items(tmp_path, "M1_oct_seed42"), load_items(tmp_path, B0))
    assert -5.0 < g["diff_pp"] < -3.0 and g["ci_low_pp"] < -5.0
    assert g["pass_preregistered"] is True and g["pass_amended_ci"] is False
    assert set(g["per_benchmark"]) == set(N_CAP) and g["per_benchmark"]["gsm8k"]["diff_pp"] == pytest.approx(-4.0)


def test_h1_supported_by_one_method_and_falsified_when_all_below_parity(tmp_path: Path) -> None:
    _write(tmp_path, B0, _records(0))
    _write(tmp_path, "M1_oct_seed42", _records(1, w_b1=0.55, w_b0=0.95))
    res = analyze_preregistered(tmp_path)
    assert res["H1"]["status"] == "supported" and res["H1"]["per_method"]["M1_oct"]["meets_all_pass_preregistered"]

    for k, m in enumerate(("M1_oct", "M2_opcd", "M3_prompt_baking")):
        _write(tmp_path, f"{m}_seed42", _records(10 + k, w_b1=0.20))
    assert analyze_preregistered(tmp_path)["H1"]["status"] == "falsified"


def test_h2_to_h6_decisions_on_synthetic_effects(tmp_path: Path) -> None:
    _write(tmp_path, B0, _records(0))
    _write(tmp_path, B1, _records(1, slope=-0.30, prefill=3.0, retained=0.4))
    _write(tmp_path, "M1_oct_seed42", _records(2, slope=-0.30, prefill=3.0, retained=0.4))  # no better than B1
    _write(tmp_path, "M2_opcd_seed42", _records(3, w_b1=0.60, voice=4.5, nll=2.0, slope=0.0, prefill=4.5, retained=0.95))
    _write(tmp_path, "B4_offpolicy_sft_distill_seed42", _records(4, w_b1=0.40))
    _write(tmp_path, "M3_prompt_baking_seed42", _records(5, w_b1=0.42))
    _write(tmp_path, "A1_opcd_forward_kl_seed42", _records(6, voice=4.6, ai_break=0.0))  # better voice, same AI-break
    _write(tmp_path, "A2_opcd_no_canon_rag_seed42", _records(7, nll=2.4))
    _write(tmp_path, "A6_opcd_no_deltanet_lora_seed42", _records(8, w_b1=0.60))  # matches M2
    res = analyze_preregistered(tmp_path)
    assert res["H2"]["status"] == "supported"  # M2 significantly beats B4 and M3 on W_pair, equal capability
    assert res["H3"]["status"] == "falsified"  # A1 >= M2 on voice and <= on AI-break
    assert res["H4"]["status"] == "supported"  # A2 has higher held-out canonical NLL
    assert res["H5"]["status"] == "supported"  # M2 beats B1 on slope, prefill and retention
    assert res["H5"]["tests"]["retention_M2_opcd_minus_B1"]["n"] == 45  # template-overlap items excluded
    assert res["H6"]["status"] == "falsified"  # A6 matches M2 (no significant W_pair advantage)
    for h in ("H1", "H2", "H3", "H4", "H5", "H6"):
        assert res[h]["status"] in STATUSES
        assert all("q_value" in t for t in res[h]["tests"].values() if t is not None)
