"""
CPU-cheap tests for the shared OPCD / Prompt-Baking KL step, OPCD on-policy sampling, and the
Prompt Pursuit frozen-teacher adapter (Bhargava et al. 2024, arXiv:2409.13697: theta_{i+1} = B(theta_i, u)).

Global context:
    Uses a 1-layer `LlamaForCausalLM` (vocab 32, hidden 16) + PEFT LoRA so every code path in
    `src/training/chunked_kl.py` and `src/training/prompt_baking.py` runs without a GPU or download.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

from src.training.chunked_kl import (
    compute_dense_chunked_kl_loss,
    merged_support_mass,
    teacher_student_merged_topk_kl,
)
from src.training.opcd import OPCD_ROLLOUT_SAMPLING
from src.training.prompt_baking import (
    STUDENT_ADAPTER,
    TEACHER_ADAPTER,
    _run_forward_kl_baking_round,
    teacher_context_factory,
)
from src.utils.logging_utils import RunLogger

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


def _round_i_adapter(tmp_path: Path) -> Path:
    """Save a non-trivial LoRA adapter playing the role of the round-i baked model theta_i."""
    path = tmp_path / "round1_final"
    get_peft_model(_tiny_base(), _lora_cfg()).save_pretrained(str(path))
    return path


def _pursuit_model(adapter_path: Path) -> PeftModel:
    """Mirror `train_prompt_baking` round >= 2: trainable student `default` + frozen `teacher` copy."""
    model = PeftModel.from_pretrained(_tiny_base(), str(adapter_path), is_trainable=True)
    model.load_adapter(str(adapter_path), adapter_name=TEACHER_ADAPTER, is_trainable=False)
    model.set_adapter(STUDENT_ADAPTER)
    return model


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


def test_prompt_pursuit_teacher_is_frozen_previous_round_adapter(tmp_path: Path) -> None:
    adapter = _round_i_adapter(tmp_path)
    model = _pursuit_model(adapter)
    reference = PeftModel.from_pretrained(_tiny_base(), str(adapter)).eval()  # theta_i alone
    with torch.no_grad():  # student drifts away from theta_i during training
        for n, p in model.named_parameters():
            if f".{STUDENT_ADAPTER}." in n and "lora_B" in n:
                p.add_(0.5)
    ids = torch.randint(0, VOCAB, (1, 10))
    model.eval()
    with torch.no_grad():
        ref_logits = reference(input_ids=ids).logits
        with model.disable_adapter():
            base_logits = model(input_ids=ids).logits
        with teacher_context_factory(model, TEACHER_ADAPTER)():
            assert model.active_adapter == TEACHER_ADAPTER
            teacher_logits = model(input_ids=ids).logits
        student_logits = model(input_ids=ids).logits
    assert torch.allclose(teacher_logits, ref_logits, atol=1e-5)  # teacher = theta_i, not theta_0
    assert not torch.allclose(teacher_logits, base_logits, atol=1e-3)
    assert not torch.allclose(student_logits, teacher_logits, atol=1e-3)
    assert model.active_adapter == STUDENT_ADAPTER
    named = dict(model.named_parameters())
    assert all(p.requires_grad for n, p in named.items() if f".{STUDENT_ADAPTER}." in n)
    assert not any(p.requires_grad for n, p in named.items() if f".{TEACHER_ADAPTER}." in n)


class _CharTokenizer:
    """Character-level fake tokenizer with a ChatML-like template (no system turn unless given)."""

    eos_token = "#"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) % VOCAB for c in text]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        body = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        return body + ("<assistant>" if add_generation_prompt else "")


def test_prompt_pursuit_round_updates_only_student_and_saves_root_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRAINER_OPTIM", "adamw_torch")  # avoid bitsandbytes paged optimizer on CPU
    model = _pursuit_model(_round_i_adapter(tmp_path))
    before = {n: p.detach().clone() for n, p in model.named_parameters() if "lora_" in n}
    trajs = [
        {"prompt": f"question {i}?", "system_prompt": "Be Pinkie.", "response": f"Okie dokie {i}!"}
        for i in range(4)  # 2 updates: the cosine-with-warmup schedule gives update 1 lr=0
    ]
    logger = RunLogger("pb_test", tmp_path / "logs", tmp_path / "live", echo_llm_io=False)
    stats = _run_forward_kl_baking_round(
        model, _CharTokenizer(), trajs, tmp_path / "ckpt", logger, round_idx=2, epochs=1,
        grad_accum=2, kl_topk=8, teacher_adapter=TEACHER_ADAPTER,
    )
    assert stats["steps"] == 2
    changed = {n for n, p in model.named_parameters() if "lora_" in n and not torch.equal(p, before[n])}
    assert changed and all(f".{STUDENT_ADAPTER}." in n for n in changed)
    ep_dir = tmp_path / "ckpt" / "round2_epoch1"
    assert (ep_dir / "adapter_model.safetensors").exists()
    assert not (ep_dir / TEACHER_ADAPTER).exists()
