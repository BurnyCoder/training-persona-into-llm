"""
Regression tests for GSM8K / MMLU answer extraction (Independent Audit #8):
    - MMLU letters are case-sensitive and the LAST explicit marker wins.
    - GSM8K follows lm-evaluation-harness: strict-match formats first, else last number.
"""

from __future__ import annotations

import pytest

from src.eval.capabilities import extract_gsm8k_prediction, extract_mcq_choice, grade_gsm8k_response


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hmm, the answer is a little tricky... but okie dokie! Final Answer: C", "C"),
        ("My choice: a delightful one, Final Answer: B", "B"),
        ("I first thought the answer is A, but wait! Final Answer: D", "D"),  # last explicit marker
        ("**Final Answer:** A", "A"),
        ("Party time! **C**", "C"),
        ("B) because cupcakes", "B"),
        ("a b c d lowercase only", None),
    ],
)
def test_mmlu_choice_extraction(text: str, expected: str | None) -> None:
    assert extract_mcq_choice(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("12 + 6 = 18 cupcakes! Final Answer: 18 ... P.S. 2 + 2 = 4", 18.0),  # old '=' rule gave 4
        ("Work... #### 1,234", 1234.0),
        ("So yeah. The answer is $72.", 72.0),
        ("**Final Answer:** 5", 5.0),
        ("We get \\boxed{3.5} slices!", 3.5),
        ("First 3 balloons, then 7 more, so 10 total!", 10.0),  # flexible-extract: last number
        ("No numbers here...", None),
    ],
)
def test_gsm8k_prediction_extraction(text: str, expected: float | None) -> None:
    assert extract_gsm8k_prediction(text) == expected


def test_gsm8k_grading_uses_strict_match_before_trailing_numbers() -> None:
    assert grade_gsm8k_response("Final Answer: 18\nP.S. 2 + 2 = 4", "6 * 3 = 18\n#### 18")
