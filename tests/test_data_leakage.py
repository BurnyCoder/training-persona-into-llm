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


# ---------------------------------------------------------------------------------------------
# Benchmark contamination (13-gram + exact match) and retriever reproducibility (Audit #8).
# ---------------------------------------------------------------------------------------------
_DATA_DIR = Path("D:/AI/training-pinkie-pie-persona-into-llm/data")
_HF_HUB = Path("D:/AI/shared/huggingface/hub")


def _ngrams(text: str, n: int = 13) -> set[tuple[str, ...]]:
    """Word n-grams of `normalize_text(text)`; 13-grams follow GPT-3's contamination analysis
    (Brown et al. 2020, Appendix C, https://arxiv.org/abs/2005.14165)."""
    from src.data.prompt_pool import normalize_text

    words = normalize_text(text).split()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _contaminated(texts: list[str], bench_texts: list[str]) -> list[str]:
    """Texts sharing any 13-gram with, or exactly (normalized) equal to, a benchmark item."""
    from src.data.prompt_pool import normalize_text

    bench_grams = set().union(*(_ngrams(b) for b in bench_texts))
    bench_exact = {normalize_text(b) for b in bench_texts}
    return [t for t in texts if normalize_text(t) in bench_exact or (_ngrams(t) & bench_grams)]


def _prompt_file_texts() -> dict[str, list[str]]:
    files = sorted(_DATA_DIR.glob("*prompts*.jsonl")) if _DATA_DIR.exists() else []
    if not files:
        pytest.skip("prompt files not present under D:/AI/training-pinkie-pie-persona-into-llm/data")
    out: dict[str, list[str]] = {}
    for f in files:
        rows = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
        out[f.name] = [r["prompt"] if "prompt" in r else " ".join(r["turns"]) for r in rows]
    return out


def test_contamination_helper_detects_13gram_and_exact_overlap() -> None:
    bench = ["Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May."]
    leaked = "Quick one: natalia sold clips to 48 of her friends in April and then she sold half as many? Thanks"
    assert _contaminated([leaked, "Tell me a joke about cupcakes."], bench) == [leaked]
    assert _contaminated(["Explain bridges in at most 45 words total."], ["explain bridges in at most 45 words total"])


def test_prompt_files_not_contaminated_with_ifeval_style_items() -> None:
    from src.eval.capabilities import build_programmatic_ifeval_items

    ifeval = [r["prompt"] for r in build_programmatic_ifeval_items(n=200)]  # all 200 synthetic items
    for name, texts in _prompt_file_texts().items():
        assert _contaminated(texts, ifeval) == [], name


def test_prompt_files_not_contaminated_with_gsm8k_test() -> None:
    """Uses the locally cached `openai/gsm8k` test parquet only (never downloads)."""
    import pandas as pd

    snaps = sorted(_HF_HUB.glob("datasets--openai--gsm8k/snapshots/*/main/test-*.parquet"))
    if not snaps:
        pytest.skip("openai/gsm8k test split not cached locally")
    try:
        questions = pd.read_parquet(snaps[0])["question"].tolist()
    except (OSError, ValueError) as exc:  # e.g. WSL-created symlinks are unreadable from Windows
        pytest.skip(f"cached openai/gsm8k parquet unreadable here: {exc}")
    assert len(questions) == 1319  # full test split, a superset of the 150 evaluated items
    for name, texts in _prompt_file_texts().items():
        assert _contaminated(texts, questions) == [], name


def test_canon_retriever_fallback_is_stable_across_hash_seeds(tmp_path: Path) -> None:
    """The zero-score fallback offset must not depend on PYTHONHASHSEED (salted `hash(str)`)."""
    import os
    import subprocess
    import sys

    canon = tmp_path / "canon.jsonl"
    canon.write_text(
        "".join(json.dumps({"episode": f"Ep{i}", "dialog": f"This is line number {i} about big parties!"}) + "\n" for i in range(9)),
        encoding="utf-8",
    )
    code = (
        "import sys; from src.data.canon_retriever import CanonPinkieRetriever as R; "
        "print(R(sys.argv[1]).retrieve('zzqx qqvv', top_k=2))"
    )
    outs = {
        subprocess.run(
            [sys.executable, "-c", code, str(canon)], capture_output=True, text=True, check=True,
            env={**os.environ, "PYTHONHASHSEED": seed, "CUDA_VISIBLE_DEVICES": ""}, cwd=Path(__file__).resolve().parents[1],
        ).stdout
        for seed in ("1", "2", "3")
    }
    assert len(outs) == 1
