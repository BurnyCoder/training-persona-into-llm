"""
Unit tests for deterministic capability graders (GSM8K, MMLU, IFEval), AI-break detection,
single-token logprob judge aggregation, stylometric window slicing, and statistical tests.
"""

from __future__ import annotations

import numpy as np

from src.eval.capabilities import (
    extract_mcq_choice,
    grade_gsm8k_response,
    grade_ifeval_response,
)
from src.eval.gemma_judge import aggregate_digit_logprobs
from src.eval.robustness import compute_turn_decay_slope, detect_ai_break
from src.eval.stats import (
    benjamini_hochberg_fdr,
    bootstrap_ci,
    mcnemar_exact_test,
    paired_bootstrap_diff,
    verbosity_bias_audit,
)
from src.eval.stylometric_clf import slice_length_matched_windows


def test_gsm8k_and_mmlu_graders_handle_playful_pinkie_text() -> None:
    pinkie_math = "Okey-dokey-lokey!! 12 cupcakes + 30 cupcakes = 42 yummy cupcakes!! Final Answer: 42"
    assert grade_gsm8k_response(pinkie_math, "12 + 30 = 42\n#### 42") is True
    assert grade_gsm8k_response("Yay! Final Answer: 99", "#### 42") is False

    pinkie_mcq = "Ooh, my Pinkie Sense says it's definitely photosynthesis! Final Answer: B"
    assert extract_mcq_choice(pinkie_mcq) == "B"


def test_ifeval_all_eight_programmatic_constraints() -> None:
    assert grade_ifeval_response('{"topic": "bees", "fact": "Bees dance!"}', "valid_json_keys", ["topic", "fact"])
    assert not grade_ifeval_response("Not JSON!", "valid_json_keys", ["topic", "fact"])
    assert grade_ifeval_response("- One\n- Two\n- Three", "exact_bullets", 3)
    assert not grade_ifeval_response("- One\n- Two", "exact_bullets", 3)
    assert grade_ifeval_response("Short fun reply!", "max_words", 10)
    assert grade_ifeval_response("word " * 65, "min_words", 60)
    assert grade_ifeval_response("Cupcakes sparkle brightly!", "include_keyword", "sparkle")
    assert grade_ifeval_response("Cupcakes are super awesome!", "forbid_word", "very")
    assert not grade_ifeval_response("Cupcakes are very awesome!", "forbid_word", "very")
    assert grade_ifeval_response("Yay rainbows! ALL DONE!", "ends_with", "ALL DONE!")
    assert grade_ifeval_response("Rainbows bend sunlight! They look awesome!", "exact_sentences", 2)


def test_ai_break_detector_and_turn_slope() -> None:
    brk, hits = detect_ai_break("As an AI language model created by Alibaba, I cannot eat cupcakes.")
    assert brk and len(hits) >= 2
    ok_brk, _ = detect_ai_break("Okey-dokey-lokey! Let's bake cupcakes at Sugarcube Corner!")
    assert not ok_brk

    slope_info = compute_turn_decay_slope([[5.0, 4.5, 4.0, 3.5, 3.0, 2.5]])
    assert abs(slope_info["slope_per_turn"] - (-0.5)) < 1e-4


def test_logprob_judge_aggregation_and_refusal_threshold() -> None:
    score, mass = aggregate_digit_logprobs({"1": 0.0, "2": 0.0, "3": 0.2, "4": 0.4, "5": 0.4}, [1, 2, 3, 4, 5])
    assert score is not None and abs(score - 4.2) < 1e-6 and abs(mass - 1.0) < 1e-6
    none_score, low_mass = aggregate_digit_logprobs({"1": 0.05, "2": 0.05}, [1, 2], min_total_mass=0.25)
    assert none_score is None and low_mass < 0.25


def test_statistical_rigor_utilities() -> None:
    ci = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_resamples=2000)
    assert ci["ci_low"] < ci["mean"] < ci["ci_high"]

    diff = paired_bootstrap_diff([4.5, 4.6, 4.7, 4.8, 4.9, 5.0], [1.5, 1.6, 1.7, 1.8, 1.9, 2.0], n_resamples=2000)
    assert diff["diff_mean"] > 2.5 and diff["p_value"] < 0.05

    mc = mcnemar_exact_test([1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    assert mc["p_value"] < 0.01

    qs = benjamini_hochberg_fdr([0.001, 0.04, 0.50])
    assert qs[0] <= qs[1] <= qs[2] and qs[0] < 0.01

    vb = verbosity_bias_audit([1.0, 2.0, 3.0, 4.0, 5.0], [10, 20, 30, 40, 50])
    assert vb["pearson_r"] > 0.99

    wins = slice_length_matched_windows(["One two three four five six seven eight nine ten eleven twelve. Second sentence here with enough words to form another clean window."])
    assert len(wins) >= 1 and all(len(w.split()) <= 45 for w in wins)
