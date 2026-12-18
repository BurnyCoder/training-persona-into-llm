"""
Per-scenario multi-turn OLS slopes (one per conversation) returned alongside the mean-curve slope,
so H5 can be tested with paired tests against B1 (Independent Audit #8).
"""

from __future__ import annotations

import math

import pytest

from src.eval.robustness import compute_turn_decay_slope


def test_per_scenario_slopes_alongside_mean_curve_slope() -> None:
    nan = float("nan")
    res = compute_turn_decay_slope([[5, 4, 3, 2, 1, 0], [3, 3, 3, 3, 3, 3], [nan, nan, nan, nan, nan, 4.0]])
    assert res["per_scenario_slopes"] == [-1.0, 0.0, None]  # < 2 finite turns -> None
    assert res["per_scenario_slope_mean"]["mean"] == pytest.approx(-0.5) and res["per_scenario_slope_mean"]["n"] == 2
    assert not math.isnan(res["slope_per_turn"])  # mean-curve slope kept for backward compatibility
