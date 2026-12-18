"""
CPU-cheap tests for the shared OPCD / Prompt-Baking KL step, OPCD on-policy sampling, and the
Prompt Pursuit frozen-teacher adapter (Bhargava et al. 2024, arXiv:2409.13697: theta_{i+1} = B(theta_i, u)).

Global context:
    Uses a 1-layer `LlamaForCausalLM` (vocab 32, hidden 16) + PEFT LoRA so every code path in
    `src/training/chunked_kl.py` and `src/training/prompt_baking.py` runs without a GPU or download.
"""

from __future__ import annotations

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

from src.training.chunked_kl import (
    compute_dense_chunked_kl_loss,
    merged_support_mass,
    teacher_student_merged_topk_kl,
)
from src.training.opcd import OPCD_ROLLOUT_SAMPLING

VOCAB = 32


def _tiny_base(seed: int = 0) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=VOCAB, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=256,
    )
    return LlamaForCausalLM(cfg).eval()


def _lora_cfg() -> LoraConfig:
    # `init_lora_weights=False` -> random non-zero B so the adapter actually changes the logits.
    return LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], init_lora_weights=False)


def test_merged_support_mass_ignores_sentinels() -> None:
    lp = torch.log(torch.tensor([[[0.5, 0.25, 1e-30]]]))
    lp[..., 2] = -1e20  # merged-union padding sentinel
    assert torch.allclose(merged_support_mass(lp), torch.tensor([[0.75]]))


def test_shared_kl_step_equals_dense_kl_when_merged_set_is_full_vocab() -> None:
    # With topk == vocab the merged set S is the full vocabulary, so p(S) = q(S) = 1 and the
    # truncated renormalized KL must equal the exact full-vocabulary KL.
    model = get_peft_model(_tiny_base(), _lora_cfg())
    torch.manual_seed(1)
    s_ids = torch.randint(0, VOCAB, (1, 12))
    t_ids = torch.cat([torch.randint(0, VOCAB, (1, 5)), s_ids[:, -6:]], dim=1)
    token_kl, cov = teacher_student_merged_topk_kl(
        model, s_ids, t_ids, response_length=6, teacher_context=model.disable_adapter,
        topk=VOCAB, direction="reverse",
    )
    s_logits = model(input_ids=s_ids).logits[:, -7:-1]
    with model.disable_adapter():
        t_logits = model(input_ids=t_ids).logits[:, -7:-1]
    dense = compute_dense_chunked_kl_loss(s_logits, t_logits, direction="reverse")
    assert token_kl.shape == (1, 6)
    assert torch.allclose(token_kl.mean(), dense, atol=1e-5)
    assert cov["student_mass_on_merged_topk"] == pytest.approx(1.0, abs=1e-5)
    assert cov["teacher_mass_on_merged_topk"] == pytest.approx(1.0, abs=1e-5)
    token_kl.mean().backward()  # gradients flow only through the student pass
    assert any(p.grad is not None for n, p in model.named_parameters() if "lora_" in n)


def test_opcd_rollout_is_untruncated_ancestral_sampling() -> None:
    # Upstream LMOps opcd ppo_trainer.yaml: temperature 1.0, top_k -1 (vLLM) / 0 (HF), top_p 1.
    assert OPCD_ROLLOUT_SAMPLING == {"do_sample": True, "top_k": 0, "top_p": 1.0}
    gen_cfg, _ = _tiny_base()._prepare_generation_config(None, temperature=1.0, **OPCD_ROLLOUT_SAMPLING)
    assert gen_cfg.top_k == 0 and gen_cfg.top_p == 1.0  # transformers would otherwise default top_k=50
