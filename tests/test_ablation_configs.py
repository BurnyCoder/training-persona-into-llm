"""
A6b parameter matching, A7 / A7b naming, and the A7b checkpoint guard (Independent Audit #8).
"""

from __future__ import annotations

import pytest
import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from src.eval.harness import evaluate_model_full
from src.utils.config import get_run_config


def _lora_param_count(model: torch.nn.Module, targets: list[str], r: int) -> int:
    """LoRA adds A (r x in) and B (out x r) per targeted Linear: r * (in + out) parameters."""
    return sum(
        r * (m.in_features + m.out_features)
        for name, m in model.named_modules()
        if isinstance(m, torch.nn.Linear) and name.split(".")[-1] in targets
    )


def test_a6b_matches_m2_trainable_lora_params_within_3_percent() -> None:
    # Qwen/Qwen3.5-4B text_config (https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json),
    # built on the meta device: shapes only, no weights, no download.
    cfg = Qwen3_5TextConfig(
        hidden_size=2560, intermediate_size=9216, num_hidden_layers=32, num_attention_heads=16,
        num_key_value_heads=4, head_dim=256, linear_key_head_dim=128, linear_num_key_heads=16,
        linear_num_value_heads=32, linear_value_head_dim=128, vocab_size=248320,
        full_attention_interval=4, attn_output_gate=True,
    )
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(cfg)
    m2, a6, a6b = (get_run_config(r) for r in ("M2_opcd", "A6_opcd_no_deltanet_lora", "A6b_opcd_no_deltanet_lora_param_matched"))
    count = lambda c: _lora_param_count(  # noqa: E731
        model,
        c["lora"]["target_modules_full_lang" if c["target_modules_preset"] == "full_lang" else "target_modules_no_deltanet"],
        int(c.get("lora_r", c["lora"]["r"])),
    )
    assert count(m2) == 32_464_896 and count(a6) == 21_233_664 and count(a6b) == 31_850_496
    assert abs(count(a6b) / count(m2) - 1) < 0.03
    assert a6b["lora_alpha"] / a6b["lora_r"] == m2["lora"]["lora_alpha"] / m2["lora"]["r"]


def test_a7_is_labelled_adapter_scaling_and_a7b_evaluates_round1_epoch1() -> None:
    assert "NOT the paper's half-baking" in get_run_config("A7_half_baking_sweep")["description"]
    a7b = get_run_config("A7b_true_half_baking")
    assert a7b["adapter_source"] == {"run_id": "M3_prompt_baking", "checkpoint": "round1_epoch1"}
    with pytest.raises(ValueError, match="round1_epoch1"):  # never silently evaluates the base model
        evaluate_model_full("A7b_true_half_baking", a7b, {}, paths=None, logger=None, adapter_path=None)


def test_a3_dpo_only_uses_m1_oct_stage1_data_and_teacher() -> None:
    """
    A3 (Stage 1 only) must reuse M1_oct's Stage-1 pair cache, teacher and optimizer settings.

    Audit #9: A3 had no `dpo_cache_filename` or teacher keys, so `oct.py` would have fallen back to
    the archived v1 local-teacher cache (`teacher_backend` default "local") instead of the v2 data.
    """
    m1, a3 = get_run_config("M1_oct"), get_run_config("A3_oct_dpo_only")
    keys = (
        "dpo_cache_filename", "reuse_rejected_filenames", "teacher_backend", "teacher_openrouter_model",
        "teacher_reasoning_effort", "teacher_max_tokens", "teacher_think_prefill", "use_canon_rag",
        "dpo_beta", "nll_loss_coef", "learning_rate", "warmup_ratio", "adam_betas", "dpo_epochs",
        "effective_batch_size", "rejected_max_new_tokens", "require_finished_teacher", "target_modules_preset",
    )
    assert {k: a3.get(k) for k in keys} == {k: m1.get(k) for k in keys}
