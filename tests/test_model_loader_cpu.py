"""
CPU-only regression tests for `src.utils.model_loader` device guards and the zero-system-prompt invariant.

Global context:
    `torch.cuda.is_available()` can return True while `torch.cuda.device_count() == 0`
    (e.g. `CUDA_VISIBLE_DEVICES=""` with an NVML-visible driver), so any
    `torch.cuda.get_device_properties(0)` call must be guarded by both checks.
"""

from __future__ import annotations

import pytest
import torch

from src.utils import model_loader as ml


def test_inference_batch_size_falls_back_when_no_cuda_device_is_visible(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INFERENCE_BATCH_SIZE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    assert ml.cuda_device_visible() is False
    assert ml.recommend_inference_batch_size(default_8gb=8, high_vram_target=60) == 8


class _SystemInjectingTokenizer:
    """Fake chat template that (wrongly) injects a default system turn, like some vendor templates do."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        body = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n" + body


def test_zero_system_prompt_invariant_raises_value_error_not_assert() -> None:
    # Must raise even under `python -O` (asserts are stripped), hence ValueError, not AssertionError.
    with pytest.raises(ValueError, match="Zero-system-prompt invariant violated"):
        ml.format_chat_prompt(_SystemInjectingTokenizer(), "hi", system_prompt=None)
