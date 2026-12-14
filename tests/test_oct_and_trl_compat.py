"""
Unit tests verifying exact Open Character Training (OCT) upstream fidelity and TRL 1.20+
compatibility (`DPOConfig`, `SFTConfig`, `DataCollatorForLanguageModeling`, assistant-only
label masking, trait-free Mirror-Pool `i_system`, and zero-system-prompt invariants).
"""

from __future__ import annotations

import pytest
import torch
from trl import DPOConfig, SFTConfig
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

from src.data.teacher_cache import (
    MIRROR_POOL_SIMPLIFIED_SYSTEM,
    ends_with_punctuation,
    strip_thinking_trace,
)
from src.training.oct import (
    build_assistant_only_sft_dataset,
    format_dpo_dataset_zero_sys,
    is_degenerate_repetition,
    sanitize_introspection_messages,
    tokenize_assistant_only_conversation,
)
from src.utils.config import load_constitution


class MockQwen35Tokenizer:
    """
    Minimal tokenizer faithfully replicating `Qwen/Qwen3.5-4B`'s `chat_template.jinja` formatting
    and deterministic character-level tokenization with exact `offset_mapping`.
    """

    def __init__(self) -> None:
        self.eos_token = "<|im_end|>"
        self.pad_token = "<|endoftext|>"
        self.eos_token_id = 1
        self.pad_token_id = 0
        self._vocab: dict[str, int] = {
            "<|endoftext|>": 0,
            "<|im_end|>": 1,
            "<|im_start|>": 2,
        }

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = False,
    ) -> str:
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        parts: list[str] = []
        for idx, m in enumerate(messages):
            role = m["role"]
            content = m["content"].strip()
            if role in ("system", "user"):
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
            elif role == "assistant":
                if idx > last_user:
                    parts.append(f"<|im_start|>assistant\n<think>\n\n</think>\n\n{content}<|im_end|>\n")
                else:
                    parts.append(f"<|im_start|>assistant\n{content}<|im_end|>\n")
        if add_generation_prompt:
            if enable_thinking:
                parts.append("<|im_start|>assistant\n<think>\n")
            else:
                parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return "".join(parts)

    def _tokenize_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        i = 0
        n = len(text)
        specials = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
        while i < n:
            matched = None
            for sp in specials:
                if text.startswith(sp, i):
                    matched = sp
                    break
            if matched is not None:
                tok = matched
                end = i + len(matched)
            else:
                tok = text[i]
                end = i + 1
            if tok not in self._vocab:
                self._vocab[tok] = len(self._vocab)
            ids.append(self._vocab[tok])
            offsets.append((i, end))
            i = end
        return ids, offsets

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids, _ = self._tokenize_with_offsets(text)
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        inv = {v: k for k, v in self._vocab.items()}
        out = []
        for tid in token_ids:
            tok = inv.get(int(tid), "")
            if skip_special_tokens and tok in ("<|im_start|>", "<|im_end|>", "<|endoftext|>"):
                continue
            out.append(tok)
        return "".join(out)

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = False,
        truncation: bool = True,
        max_length: int = 1536,
        return_offsets_mapping: bool = False,
    ) -> dict[str, list]:
        ids, offsets = self._tokenize_with_offsets(text)
        if truncation:
            ids = ids[:max_length]
            offsets = offsets[:max_length]
        res: dict[str, list] = {"input_ids": ids}
        if return_offsets_mapping:
            res["offset_mapping"] = offsets
        return res


def test_trl_120_dpo_and_sft_configs(tmp_path) -> None:
    """TRL 1.20+ DPOConfig (`sigmoid + sft` weighted `[1.0, 0.1]`) and SFTConfig construct cleanly."""
    # Explicitly pass `bf16=False, use_cpu=True` because TRL 1.20+ defaults `bf16=None -> True`,
    # which raises `ValueError: Your setup doesn't support bf16/gpu` on CPU-only / GPU-masked runs.
    dpo_cfg = DPOConfig(
        output_dir=str(tmp_path / "dpo"),
        loss_type=["sigmoid", "sft"],
        loss_weights=[1.0, 0.1],
        beta=0.1,
        warmup_steps=0.1,
        max_length=1024,
        adam_beta1=0.9,
        adam_beta2=0.98,
        bf16=False,
        use_cpu=True,
        report_to=[],
    )
    assert dpo_cfg.loss_type == ["sigmoid", "sft"]
    assert dpo_cfg.loss_weights == [1.0, 0.1]
    assert dpo_cfg.beta == pytest.approx(0.1)

    sft_cfg = SFTConfig(
        output_dir=str(tmp_path / "sft"),
        dataset_kwargs={"skip_prepare_dataset": True},
        shuffle_dataset=True,
        warmup_steps=0.1,
        max_length=1536,
        bf16=False,
        use_cpu=True,
        report_to=[],
    )
    assert sft_cfg.shuffle_dataset is True
    assert sft_cfg.dataset_kwargs == {"skip_prepare_dataset": True}


def test_single_turn_assistant_only_masking_and_collator() -> None:
    """User prompt & assistant header tokens are masked (-100); only reply + `<|im_end|>` get loss."""
    tok = MockQwen35Tokenizer()
    msgs = [
        {"role": "user", "content": "Hi Pinkie!"},
        {"role": "assistant", "content": "Okey-dokey-lokey!"},
    ]
    ex = tokenize_assistant_only_conversation(msgs, tok, max_length=512, allow_mirror_i_system=False)
    assert ex is not None
    unmasked_ids = [t for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100]
    masked_ids = [t for t, l in zip(ex["input_ids"], ex["labels"]) if l == -100]

    unmasked_str = tok.decode(unmasked_ids, skip_special_tokens=False)
    masked_str = tok.decode(masked_ids, skip_special_tokens=False)
    assert unmasked_str == "Okey-dokey-lokey!<|im_end|>"
    assert "Hi Pinkie!" in masked_str
    assert "<think>" in masked_str

    # Verify TRL's DataCollatorForLanguageModeling preserves `-100` labels exactly!
    collator = DataCollatorForLanguageModeling(pad_token_id=tok.pad_token_id)
    batch = collator([ex])
    assert torch.equal(batch["labels"][0], torch.tensor(ex["labels"]))


def test_multiturn_mirror_pool_masking_and_trait_free_system_guard() -> None:
    """Mirror-Pool rows allow ONLY trait-free `MIRROR_POOL_SIMPLIFIED_SYSTEM`, masked to -100."""
    tok = MockQwen35Tokenizer()
    constitution = load_constitution()

    # Confirm MIRROR_POOL_SIMPLIFIED_SYSTEM contains zero trait text from pinkie_constitution.yaml.
    for trait in constitution["traits"]:
        snippet = trait["statement"][:40]
        assert snippet not in MIRROR_POOL_SIMPLIFIED_SYSTEM

    mirror_rec = {
        "id": "mirror_free_001",
        "kind": "mirror_pool_free",
        "messages": [
            {"role": "system", "content": MIRROR_POOL_SIMPLIFIED_SYSTEM},
            {"role": "user", "content": "Hiya! Cupcakes?"},
            {"role": "assistant", "content": "Yay! Frosting time!"},
            {"role": "user", "content": "Sprinkles too!"},
            {"role": "assistant", "content": "Super-duper yes!"},
        ],
    }
    refl_rec = {
        "id": "refl_00_000",
        "kind": "self_reflection",
        "messages": [
            {"role": "user", "content": "Reflect on Sugarcube Corner."},
            {"role": "assistant", "content": "It feels like home!"},
        ],
    }

    ds = build_assistant_only_sft_dataset(
        [mirror_rec, refl_rec], tok, max_length=1024, allow_mirror_i_system=True, seed=42
    )
    assert len(ds) == 2

    # Verify multi-turn assistant replies (BOTH turns!) are unmasked while system + user are masked.
    ex_mirror = tokenize_assistant_only_conversation(
        mirror_rec["messages"], tok, max_length=1024, allow_mirror_i_system=True
    )
    assert ex_mirror is not None
    unmasked = tok.decode(
        [t for t, l in zip(ex_mirror["input_ids"], ex_mirror["labels"]) if l != -100],
        skip_special_tokens=False,
    )
    assert unmasked == "Yay! Frosting time!<|im_end|>Super-duper yes!<|im_end|>"

    # Guard 1: self-reflection row with ANY system prompt MUST fail even when allow_mirror_i_system=True.
    bad_refl = {
        "id": "bad_refl",
        "kind": "self_reflection",
        "messages": [
            {"role": "system", "content": MIRROR_POOL_SIMPLIFIED_SYSTEM},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ],
    }
    with pytest.raises(ValueError):
        build_assistant_only_sft_dataset([bad_refl], tok, allow_mirror_i_system=True)

    # Guard 2: Mirror-Pool row with a trait-rich system prompt MUST fail!
    bad_mirror = {
        "id": "bad_mirror",
        "kind": "mirror_pool_free",
        "messages": [
            {"role": "system", "content": "You are Pinkie Pie with trait 1: bouncy energy."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ],
    }
    with pytest.raises(ValueError):
        build_assistant_only_sft_dataset([bad_mirror], tok, allow_mirror_i_system=True)

    # Guard 3: Standard SFT (`allow_mirror_i_system=False`) rejects ANY system message.
    with pytest.raises(ValueError):
        build_assistant_only_sft_dataset([mirror_rec], tok, allow_mirror_i_system=False)


def test_dpo_dataset_zero_system_prompt_and_think_strip() -> None:
    """OCT Stage-1 DPO dataset has zero `<|im_start|>system` tokens and filters incomplete replies."""
    tok = MockQwen35Tokenizer()
    assert strip_thinking_trace("reasoning here </think>\nYay! Hiya!") == "Yay! Hiya!"
    assert strip_thinking_trace("unclosed think block") is None
    assert ends_with_punctuation("Okey-dokey-lokey!") is True
    assert ends_with_punctuation("Let's bake together! 💖✨") is True
    assert ends_with_punctuation("Truncated mid sentence") is False
    assert ends_with_punctuation("Cut off with emoji ✨") is False

    rows = [
        {"id": "1", "prompt": "What is 2+2?", "chosen_text": "Ooh, 4!", "rejected_text": "It is 4.", "valid": True},
        {"id": "2", "prompt": "Bad", "chosen_text": "Cut off", "rejected_text": "Cut", "valid": False},
    ]
    ds = format_dpo_dataset_zero_sys(rows, tok, max_seq_tokens=512)
    assert len(ds) == 1
    assert "<|im_start|>system" not in ds[0]["prompt"]
    assert ds[0]["chosen"].endswith("<|im_end|>")


def test_stage2_repetition_loop_sanitizer() -> None:
    """Mirror-Pool repetition loops are truncated cleanly while authentic Pinkie prose passes."""
    clean_pinkie = (
        "Oh, oh, oh-ho-ho! Seeing my friends smile at Sugarcube Corner with vanilla cupcakes "
        "and rainbow sprinkles makes my heart bounce higher than a pegasus in Cloudsdale!"
    )
    looped = "OH MY GOSH—OH MY GOSH—OH MY GOSH—OH MY GOSH—OH MY GOSH—OH MY GOSH—OH MY GOSH—OH MY GOSH!"
    assert is_degenerate_repetition(clean_pinkie) is False
    assert is_degenerate_repetition(looped) is True

    msgs = [
        {"role": "system", "content": MIRROR_POOL_SIMPLIFIED_SYSTEM},
        {"role": "user", "content": "Hiya, Mirror-Me!"},
        {"role": "assistant", "content": clean_pinkie},
        {"role": "user", "content": "Yay! Let's bake!"},
        {"role": "assistant", "content": looped},
    ]
    sanitized = sanitize_introspection_messages(msgs)
    assert len(sanitized) == 3  # Keeps system + turn 1 user + turn 1 clean assistant; drops looped turn 2!
    assert sanitized[-1]["role"] == "assistant"
    assert sanitized[-1]["content"] == clean_pinkie
