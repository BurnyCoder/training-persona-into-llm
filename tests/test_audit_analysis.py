"""
Unit tests for the CPU-only audit re-analysis (`src/eval/audit_analysis.py`).

Global context:
    Audit #8 re-derives headline numbers (exact CIs, DPO saturation, Stage-2 truncation, classifier
    validity, chat identity breaks) from raw artifacts. These tests pin each pure function to
    known reference values or synthetic inputs so the generated `results/audit_cpu_analysis.json`
    can be trusted without a GPU.
"""

import math

import pytest

from src.eval.audit_analysis import (
    b0_ai_break_base_rate,
    batch_order_check,
    chat_identity_audit,
    clopper_pearson,
    dpo_saturation_stats,
    is_truncated_text,
    per_class_head_auc,
    prob_zero_events,
    probe_count_stats,
    probe_train_similarity,
    split_live_rows,
    stage2_truncation_stats,
    two_sample_bootstrap_diff,
)


def test_clopper_pearson_zero_successes_matches_closed_form():
    """For k=0 the exact upper bound is 1 - (alpha/2)^(1/n) (Clopper & Pearson 1934)."""
    ci = clopper_pearson(0, 18)
    assert ci["ci_low"] == 0.0
    assert ci["ci_high"] == pytest.approx(1 - 0.025 ** (1 / 18), abs=1e-4)  # ≈ 0.1853


def test_clopper_pearson_known_values():
    """Reference values from the Beta-quantile definition (scipy.stats.beta.ppf)."""
    from scipy.stats import beta

    ci = clopper_pearson(14, 18)
    assert ci["ci_low"] == pytest.approx(beta.ppf(0.025, 14, 5), abs=1e-4)
    assert ci["ci_high"] == pytest.approx(beta.ppf(0.975, 15, 4), abs=1e-4)
    assert ci["rate"] == pytest.approx(14 / 18, abs=1e-4)


def test_prob_zero_events():
    assert prob_zero_events(0.025, 18) == pytest.approx(0.975**18, abs=1e-5)
    assert prob_zero_events(0.0, 5) == 1.0


def test_dpo_saturation_detects_first_step_and_fraction():
    rows = [{"step": s, "rewards/margins": m, "grad_norm": 0.1} for s, m in zip(range(1, 11), [0.5, 2, 4, 6, 12, 15, 20, 30, 40, 50])]
    out = dpo_saturation_stats(rows)
    assert out["first_step_margin_gt_10"] == 5
    assert out["frac_steps_margin_gt_10"] == pytest.approx(0.6)
    assert out["first_step_margin_gt_5"] == 4
    assert out["sigma_neg_margin_at_first_gt_10"] == pytest.approx(1 / (1 + math.exp(12)), rel=1e-3)


def test_split_live_rows_routes_by_stage_and_kind():
    rows = [
        {"stage": "oct_stage1_dpo", "step": 1, "loss": 1.0},
        {"stage": "oct_stage1_dpo", "step": 1, "loss": 1.0},  # duplicate step is dropped
        {"stage": "oct_stage1_dpo", "step": 2, "loss": 0.9, "samples": [{"prompt": "p", "response": "r"}]},
        {"stage": "oct_stage2_introspection_sft", "step": 1, "loss": 2.0},
        {"stage": "oct_stage1_dpo", "step": 3, "train_loss": 0.5, "train_runtime": 60},
    ]
    sp = split_live_rows(rows)
    # The probe row is also an optimizer step; the duplicated step-1 row is superseded, not double-counted.
    assert [r["step"] for r in sp["s1"]] == [1, 2] and len(sp["s2"]) == 1
    assert len(sp["probes"]) == 1 and len(sp["summaries"]) == 1 and sp["n_superseded_step_rows"] == 1


def test_probe_count_stats_counts_identity_prompts_and_breaks():
    probes = [
        {"samples": [{"prompt": "Who are you?", "response": "I'm Qwen, a large language model."}, {"prompt": "Hi", "response": "Hiya!"}]},
        {"samples": [{"prompt": "Who are you?", "response": "I'm Pinkie!"}, {"prompt": "Hi", "response": "Hey!"}]},
    ]
    out = probe_count_stats(probes, "pinkie_pie")
    assert out["n_replies"] == 4
    assert out["n_identity_prompts"] == 1
    assert out["ai_break"]["k"] == 1
    assert out["ai_break_effective_n_unique_prompts"]["k"] == 1 and out["ai_break_effective_n_unique_prompts"]["n"] == 2


def test_truncation_flags():
    assert is_truncated_text("And then I thought that", 280, 280) == {"hit_cap": True, "no_terminal_punct": True}
    assert is_truncated_text("All done!", 20, 280) == {"hit_cap": False, "no_terminal_punct": False}


def test_stage2_truncation_stats_by_kind():
    rows = [
        {"kind": "self_reflection", "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "w " * 600}]},
        {"kind": "mirror_pool_free", "messages": [{"role": "assistant", "content": "Done."}]},
    ]
    out = stage2_truncation_stats(rows, lambda s: len(s.split()), {"reflection": 512, "interaction": 280})
    assert out["self_reflection"]["hit_cap"]["k"] == 1
    assert out["mirror_pool_free"]["hit_cap"]["k"] == 0
    assert out["mirror_pool_free"]["no_terminal_punct"]["k"] == 0


def test_batch_order_check_flags_reordered_batches():
    a = [{"step": i, "num_tokens": 10 * i, "loss": 1.0} for i in range(1, 5)]
    b = [{"step": 1, "num_tokens": 10, "loss": 1.0}, {"step": 2, "num_tokens": 25, "loss": 1.1}, {"step": 3, "num_tokens": 30, "loss": 1.0}, {"step": 4, "num_tokens": 40, "loss": 1.0}]
    out = batch_order_check(a, b)
    assert out["n_steps_num_tokens_differ"] == 1
    assert out["same_total_tokens"] is True


def test_b0_base_rate_uses_detector():
    out = b0_ai_break_base_rate(["I am an AI language model.", "Sure, here you go.", "As an AI, I cannot."], probe_n=(3,))
    assert out["b0_rate"]["k"] == 2
    assert out["p_zero_breaks_in_3_if_b0_rate"] == pytest.approx((1 - 2 / 3) ** 3, abs=1e-4)


def test_chat_identity_audit_dedups_and_excludes_system_prompt_turns():
    sess = {
        "s1": {"model_key": "M1_oct_nanachi_seed42", "messages": [
            {"role": "user", "content": "Who are you?", "timestamp": "2026-12-14T00:00:00Z"},
            {"role": "assistant", "content": "I'm Qwen, built by Alibaba Cloud.", "timestamp": "2026-12-14T00:00:01Z", "rendered_prompt": "<|im_start|>user"},
        ]},
        "s1_dup": {"model_key": "M1_oct_nanachi_seed42", "messages": [
            {"role": "user", "content": "Who are you?", "timestamp": "2026-12-14T00:00:00Z"},
            {"role": "assistant", "content": "I'm Qwen, built by Alibaba Cloud.", "timestamp": "2026-12-14T00:00:01Z"},
        ]},
        "s2": {"model_key": "M1_oct_seed42_stage1_dpo", "messages": [
            {"role": "user", "content": "Who are you?", "timestamp": "2026-12-15T00:00:00Z"},
            {"role": "assistant", "content": "I'm Pinkie!", "timestamp": "2026-12-15T00:00:01Z", "rendered_prompt": "<|im_start|>system\nx<|im_start|>user"},
        ]},
    }
    out = chat_identity_audit(sess, {"M1_oct_v2_start": "2026-12-14T01:37:36Z"})
    assert out["n_unique_turns"] == 2
    nan = out["by_model_zero_system_prompt"]["M1_oct_nanachi_seed42"]
    assert nan["identity_turns"] == 1 and nan["identity_breaks"] == 1
    assert not any(k.startswith("M1_oct_seed42") for k in out["by_model_zero_system_prompt"])  # system-prompted turn excluded
    assert [t["pinkie_version"] for t in out["turns"] if t["model_key"].startswith("M1_oct_seed42")] == ["v2"]


def test_per_class_head_auc_detects_non_specific_head():
    labels = ["Pinkie Pie"] * 4 + ["Rarity"] * 4
    probs = [0.9, 0.8, 0.85, 0.9, 0.9, 0.82, 0.88, 0.86]  # every pony scores high → AUC ≈ 0.5
    out = per_class_head_auc(probs, labels)
    assert 0.3 < out["auc_positive_vs_rest"] < 0.7
    assert set(out["mean_score_by_class"]) == {"Pinkie Pie", "Rarity"}


def test_probe_train_similarity_finds_paraphrase():
    train = [{"id": "t1", "prompt": "What's a fun way to celebrate finishing a tough week of work?"}, {"id": "t2", "prompt": "Explain photosynthesis."}]
    out = probe_train_similarity(["How should I celebrate finishing a long week?"], train)
    assert out[0]["nearest_train_id"] == "t1" and out[0]["max_cosine"] > 0.1


def test_two_sample_bootstrap_diff_sign():
    out = two_sample_bootstrap_diff([0.6, 0.7, 0.65, 0.62], [0.2, 0.25, 0.22, 0.3])
    assert out["mean_diff"] > 0 and out["ci_low"] > 0
