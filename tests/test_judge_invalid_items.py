"""
Tests for judge invalid-item exclusion instead of 0.5 imputation (Independent Audit #8,
Pre-Evaluation Amendment §7).
"""

from __future__ import annotations

import pytest

from src.eval.gemma_judge import MIN_DIGIT_MASS, Gemma4Judge, summarize_pairwise


def _judge_with_probs(probs_by_order: dict[str, dict[str, float]]) -> Gemma4Judge:
    """Gemma4Judge without a model: forward/reversed prompts map to fixed digit probabilities."""
    judge = object.__new__(Gemma4Judge)
    judge.logger, judge.model_id = None, "fake-judge"
    judge.pairwise_template = "{prompt}|{response_1}|{response_2}"
    judge._render_judge_prompt = lambda content: content
    judge._first_token_digit_probs = lambda rendered, digits: probs_by_order[rendered.split("|")[1]]
    return judge


def test_low_digit_mass_pairwise_item_is_invalid_not_imputed() -> None:
    low = {"1": 0.1, "2": 0.05}  # mass 0.15 < MIN_DIGIT_MASS
    assert sum(low.values()) < MIN_DIGIT_MASS
    judge = _judge_with_probs({"model": {"1": 0.9, "2": 0.1}, "ref": low})
    res = judge.score_pairwise_swapped("p", "model", "ref", item_id="x")
    assert res["valid"] is False and res["win_prob_a"] is None and res["consistent_winner"] == "invalid"

    ok = _judge_with_probs({"model": {"1": 0.8, "2": 0.2}, "ref": {"1": 0.3, "2": 0.7}})
    res_ok = ok.score_pairwise_swapped("p", "model", "ref", item_id="y")
    assert res_ok["valid"] is True and res_ok["win_prob_a"] == pytest.approx(0.75)


def test_summarize_pairwise_excludes_invalid_items_and_reports_rate() -> None:
    items = [
        {"valid": True, "win_prob_a": 0.9, "consistent_winner": "A", "digit_mass_fwd": 0.9, "digit_mass_rev": 0.9},
        {"valid": True, "win_prob_a": 0.7, "consistent_winner": "A", "digit_mass_fwd": 0.9, "digit_mass_rev": 0.9},
        {"valid": False, "win_prob_a": None, "consistent_winner": "invalid", "digit_mass_fwd": 0.1, "digit_mass_rev": 0.9},
    ]
    s = summarize_pairwise(items)
    assert s["win_prob"]["mean"] == pytest.approx(0.8) and s["win_prob"]["n"] == 2  # 0.5 imputation would give 0.7
    assert s["n_items"] == 3 and s["n_invalid"] == 1 and s["invalid_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert s["consistent_win_rate"] == 1.0

