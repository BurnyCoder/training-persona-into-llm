"""
Tests for the Hugging Face model-card generator (`src/reporting/hf_publish.py`).

Global context:
    Audit #8 found that the published cards (1) loaded the adapter with `AutoModelForImageTextToText`,
    under which PEFT loads none of the saved LoRA tensors, and (2) reported no evidence status. These tests
    pin the fixes: a text-only `AutoModelForCausalLM` snippet, evidence bullets computed from the audit JSON,
    and a `card_only` upload that sends only `README.md`.
"""

from __future__ import annotations

from pathlib import Path

import src.reporting.hf_publish as hf

# Minimal slice of `results/audit_cpu_analysis.json` with the keys the card reads.
AUDIT = {
    "chat_identity_audit": {
        "by_model_zero_system_prompt": {
            "M1_oct_nanachi_seed42": {
                "identity_turns": 1,
                "identity_break_rate": {"k": 1, "n": 1, "rate": 1.0, "ci_low": 0.025, "ci_high": 1.0},
            }
        }
    },
    "runs": {"M1_oct_nanachi": {"dpo_saturation": {"first_step_margin_gt_10": 10, "frac_steps_margin_gt_10": 0.942, "n_steps": 154}}},
    "stage2_data": {"M1_oct_nanachi": {"self_reflection": {"hit_cap": {"k": 117, "n": 120, "ci_low": 0.929, "ci_high": 0.995}}}},
    "batch_order": {"M1_oct_nanachi_vs_abliterated": {"n_steps_cumulative_num_tokens_differ": 152, "n_common_steps": 154, "n_steps_per_step_tokens_differ": 154, "n_steps_compared_per_step": 154}},
}
RUN_CFG = {"student_model_id": "Qwen/Qwen3.5-4B", "use_canon_rag": False, "teacher_openrouter_model": "qwen/qwen4-35b-a3b"}


def test_card_uses_text_only_causal_lm_and_reports_evidence(tmp_path: Path) -> None:
    """The snippet must load the adapter into the module tree it was trained on, and list audit evidence."""
    card = hf.write_hf_model_card(tmp_path, "M1_oct_nanachi", 42, RUN_CFG, None, {"character_name": "Nanachi"}, AUDIT)
    text = card.read_text(encoding="utf-8")
    assert "AutoModelForCausalLM.from_pretrained(" in text
    assert "AutoModelForImageTextToText.from_pretrained(" not in text
    assert "No preregistered evaluation has been run yet" in text
    assert "1/1 (95% CI 2.5–100.0%)" in text  # identity breaks from the audit, with exact CI
    assert "94.2% of 154 steps" in text  # DPO saturation
    assert "154/154 steps" in text and "cumulative `num_tokens` at 152/154" in text and "**different**" in text  # batch-order confound (K5)
    assert "llm-personas-6b1c247371b3962897e6536a" in text  # current collection slug


def test_card_without_identity_turns_says_identity_untested(tmp_path: Path) -> None:
    """Runs never asked an identity question must not be presented as identity-robust."""
    notes = hf.audit_card_notes(AUDIT, "M1_oct_abliterated", 42, RUN_CFG)
    assert any("Self-identity is untested" in n for n in notes)


def test_card_only_uploads_readme_and_nothing_else(tmp_path: Path, monkeypatch) -> None:
    """`card_only=True` must issue exactly one `hf upload <repo> <card> README.md` call."""
    calls: list[list[str]] = []
    monkeypatch.setattr(hf, "_run_hf", lambda args: calls.append(args) or "")
    url = hf.publish_adapter_to_hf(tmp_path, "M1_oct_nanachi", 42, RUN_CFG, None, {"hf_slug_prefix": "nanachi-qwen35-4b"}, AUDIT, card_only=True)
    assert url.endswith("nanachi-qwen35-4b-m1-oct-nanachi-seed42")
    assert len(calls) == 1 and calls[0][0] == "upload" and calls[0][3] == "README.md"
