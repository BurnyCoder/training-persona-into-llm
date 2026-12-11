"""
Anti-leakage and zero-system-prompt invariant unit tests (`AGENTS.md` Invariants #1 and #2).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.data.canon_retriever import CanonPinkieRetriever
from src.data.mlp_corpus import clean_utterance, split_episodes
from src.data.prompt_pool import deduplicate_against_existing
from src.utils.model_loader import format_chat_prompt


class _FakeQwenTokenizer:
    """Minimal mock mimicking Qwen3.5's chat template for offline invariant testing."""

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
            parts.append("<think>\n\n</think>\n\n" if not enable_thinking else "<think>\n")
        return "".join(parts)


def test_zero_system_prompt_invariant_enforced() -> None:
    tok = _FakeQwenTokenizer()
    rendered = format_chat_prompt(tok, "What is 2 + 2?", system_prompt=None, enable_thinking=False)
    assert "<|im_start|>system" not in rendered
    assert "<think>\n\n</think>" in rendered

    # Passing a hidden system role inside user_messages MUST raise ValueError!
    with pytest.raises(ValueError, match="Zero-system-prompt"):
        format_chat_prompt(
            tok,
            [{"role": "system", "content": "sneaky"}, {"role": "user", "content": "hi"}],
            system_prompt=None,
        )


def test_episode_splits_strictly_disjoint_and_deterministic() -> None:
    eps = [f"Episode_{i:03d}" for i in range(100)]
    s1 = split_episodes(eps, seed=42)
    s2 = split_episodes(list(reversed(eps)), seed=42)
    assert s1 == s2
    assert set(s1["train"]).isdisjoint(s1["val"])
    assert set(s1["train"]).isdisjoint(s1["test"])
    assert set(s1["val"]).isdisjoint(s1["test"])
    assert len(s1["train"]) == 80 and len(s1["val"]) == 10 and len(s1["test"]) == 10


def test_canon_retriever_blocks_val_or_test_episode_leakage(tmp_path: Path) -> None:
    manifest = {
        "episode_splits": {
            "train": ["Ep1"],
            "val": ["EpVal"],
            "test": ["EpTest"],
        }
    }
    manifest_p = tmp_path / "mlp_episode_splits.json"
    manifest_p.write_text(json.dumps(manifest), encoding="utf-8")

    # Good train-only canon file succeeds.
    good_p = tmp_path / "good.jsonl"
    good_p.write_text(
        json.dumps({"episode": "Ep1", "dialog": "Hi, I'm Pinkie Pie and I threw this party just for you!"}) + "\n",
        encoding="utf-8",
    )
    ret = CanonPinkieRetriever(good_p, manifest_path=manifest_p)
    assert len(ret.retrieve("birthday party", top_k=1)) == 1

    # Leaked test episode MUST trigger hard AssertionError!
    bad_p = tmp_path / "bad.jsonl"
    bad_p.write_text(
        json.dumps({"episode": "EpTest", "dialog": "Ooh ooh this leaked from a test episode!"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="Data leakage detected"):
        CanonPinkieRetriever(bad_p, manifest_path=manifest_p)


def test_prompt_deduplication_removes_exact_and_near_duplicates() -> None:
    existing = ["Explain how gradient descent works in neural networks."]
    candidates = [
        {"prompt": "explain how gradient descent works in neural networks"},  # exact normalized dup
        {"prompt": "Explain how gradient descent works in neural networks please!"},  # near dup > 0.80
        {"prompt": "Write a haiku about baking vanilla cupcakes in Ponyville."},  # distinct
    ]
    kept = deduplicate_against_existing(candidates, existing, cosine_threshold=0.80)
    assert len(kept) == 1
    assert "cupcakes" in kept[0]["prompt"]


def test_clean_utterance_strips_stage_directions_keeps_punctuation() -> None:
    raw = "[deep gasp] Hi! (bouncing) Were ya surprised?! Were ya?!"
    assert clean_utterance(raw) == "Hi! Were ya surprised?! Were ya?!"
