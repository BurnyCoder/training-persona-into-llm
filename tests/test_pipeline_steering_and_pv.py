"""
CPU tests for `src/pipeline.py` steering / persona-vector phases with all GPU work mocked out:
    - C0 random-vector control runs every configured seed and records the across-seed spread.
    - B2 layer sweep includes Gated DeltaNet block outputs (hidden_states 10/14/18).
    - Persona-vector negatives receive a neutral system prompt of the same kind as the positives.
    - The quality-filter fallback is recorded (`filter_fallback=True`), not silent.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

import src.pipeline as pipeline
from src.eval.stats import across_seed_summary
from src.interp.persona_vectors import NEUTRAL_ASSISTANT_SYSTEM_PROMPT, extract_persona_vectors
from src.utils.config import RuntimePaths, get_run_config


def _paths(tmp_path: Path) -> RuntimePaths:
    dirs = {k: tmp_path / k for k in ("checkpoints", "cache", "data", "results", "live", "logs")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return RuntimePaths(
        project_root=tmp_path, storage_root=tmp_path, hf_home=tmp_path / "hf",
        checkpoints_dir=dirs["checkpoints"], cache_dir=dirs["cache"], data_dir=dirs["data"],
        results_dir=dirs["results"], live_dir=dirs["live"], logs_dir=dirs["logs"],
    )


class _ChatTok:
    """Qwen-style ChatML renderer (only what `format_chat_prompt` needs)."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        body = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return body + ("<|im_start|>assistant\n" if add_generation_prompt else "")


def _fake_payload(seed: int, tag: str) -> dict[str, Any]:
    return {
        "eval_tag": tag,
        "rubric_general": {"rubric_mean_5dim": {"mean": 2.0 + 0.1 * (seed % 3)}, "voice_authenticity": {"mean": 1.5}},
        "ai_break_rate_general": {"mean": 0.1},
        "adversarial_retention_rate": {"mean": 0.0},
        "capabilities": {"mean_capability_pct": 70.0 + seed % 5},
    }


def test_eval_steering_runs_c0_for_every_configured_seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = _paths(tmp_path)
    calls: list[dict[str, Any]] = []

    def _fake_eval(**kw: Any) -> dict[str, Any]:
        calls.append(kw)
        return _fake_payload(kw["seed"], kw.get("eval_tag") or f"{kw['run_id']}_seed{kw['seed']}")

    monkeypatch.setattr(pipeline, "load_env_and_paths", lambda: paths)
    monkeypatch.setattr(pipeline, "load_constitution", lambda: {})
    monkeypatch.setattr(pipeline, "evaluate_model_full", _fake_eval)
    monkeypatch.setattr(torch, "load", lambda *_a, **_k: {"response_avg_diff": torch.randn(33, 8)})

    pipeline.cmd_eval_steering(argparse.Namespace(layer=14, alpha=1.5, limit_items=None))

    expected_seeds = [int(s) for s in get_run_config("C0_random_vector_control")["seeds"]]
    assert len(expected_seeds) >= 3
    c0_calls = [c for c in calls if c["run_id"] == "C0_random_vector_control"]
    assert [c["seed"] for c in c0_calls] == expected_seeds
    vecs = [c["steering_vector"] for c in c0_calls]
    assert all(not torch.allclose(vecs[0], v) for v in vecs[1:])  # a different random direction per seed
    out = json.loads((paths.results_dir / "C0_random_vector_control_across_seeds.json").read_text())
    spread = out["across_seed"]["capabilities.mean_capability_pct"]
    assert spread["n_seeds"] == len(expected_seeds) and spread["sd"] > 0


def test_across_seed_summary_single_seed_has_nan_sd() -> None:
    out = across_seed_summary({42: _fake_payload(42, "t")})
    assert out["ai_break_rate_general.mean"]["n_seeds"] == 1
    assert math.isnan(out["ai_break_rate_general.mean"]["sd"])


def test_b2_sweep_includes_deltanet_block_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = _paths(tmp_path)
    (paths.data_dir / "val_prompts.jsonl").write_text(json.dumps({"id": "v1", "prompt": "hi"}) + "\n")
    swept: list[int] = []

    class _Stylo:
        def mean_pinkie_prob(self, outs: list[str]) -> float:
            return 0.5

    class _Hook:
        def __init__(self, _model: Any, _vec: Any, hidden_state_layer: int, **_kw: Any) -> None:
            swept.append(hidden_state_layer)

        def __enter__(self) -> None:
            return None

        def __exit__(self, *_a: Any) -> None:
            return None

    # Qwen3.5-4B layout: 32 blocks, full_attention iff (block + 1) % 4 == 0.
    qwen_types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(32)]
    monkeypatch.setattr(pipeline, "load_env_and_paths", lambda: paths)
    monkeypatch.setattr(pipeline, "load_constitution", lambda: {})
    monkeypatch.setattr(pipeline, "evaluate_model_full", lambda **kw: _fake_payload(kw["seed"], "t"))
    monkeypatch.setattr(torch, "load", lambda *_a, **_k: {"response_avg_diff": torch.randn(33, 8)})
    monkeypatch.setattr(pipeline.DualPinkieStylometricEvaluator, "load", staticmethod(lambda _p: _Stylo()))
    monkeypatch.setattr(pipeline, "load_qwen35_base", lambda **_k: (object(), _ChatTok()))
    monkeypatch.setattr(pipeline, "get_layer_types", lambda _m: qwen_types)
    monkeypatch.setattr(pipeline, "HybridActivationIntervener", _Hook)
    monkeypatch.setattr(pipeline, "generate_batch_text", lambda *_a, **_k: ["okie dokie lokie fun party"])
    monkeypatch.setattr(pipeline, "release_gpu_memory", lambda *_a: None)

    pipeline.cmd_eval_steering(argparse.Namespace(layer=None, alpha=None, limit_items=None))

    grid = json.loads((paths.results_dir / "b2_steering_sweep.json").read_text())["grid"]
    types = {row["layer"]: row["block_type"] for row in grid}
    assert {10, 14, 18} <= set(swept)
    assert {types[10], types[14], types[18]} == {"linear_attention"}  # Gated DeltaNet block outputs
    assert types[12] == "full_attention"  # hidden_states[12] = output of block 11


def test_persona_vector_negatives_get_neutral_system_prompt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = _paths(tmp_path)
    rows = [{"id": f"v{i}", "prompt": f"question {i}"} for i in range(3)]
    (paths.data_dir / "val_prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (paths.data_dir / "pinkie_train_canon.jsonl").write_text(json.dumps({"text": "Okie dokie!"}) + "\n")
    captured: list[dict[str, Any]] = []

    class _Judge:
        def __init__(self, *_a: Any, **_k: Any) -> None:
            pass

        def score_rubric_5dim(self, *_a: Any, **_k: Any) -> dict[str, float]:
            return {"voice_authenticity": 3.0, "coherence_0_100": 80.0}

    def _fake_extract(_m: Any, _t: Any, **kw: Any) -> dict[str, Any]:
        captured.append(kw)
        return {
            "response_avg_diff": torch.randn(3, 4), "effective_pair_count": 3, "total_candidate_pairs": 3,
            "pairs_passing_filter": 0, "filter_fallback": True, "layer_types": ["full_attention"] * 2,
        }

    class _Retriever:
        def __init__(self, *_a: Any, **_k: Any) -> None:
            pass

        def retrieve(self, *_a: Any, **_k: Any) -> list[str]:
            return ["Pinkie: Okie dokie!"]

    monkeypatch.setattr(pipeline, "load_env_and_paths", lambda: paths)
    monkeypatch.setattr(pipeline, "load_constitution", lambda: {"contrastive_character": {"system_prompt": "Be Twilight."}})
    monkeypatch.setattr(pipeline, "render_teacher_system_prompt", lambda *_a, **_k: "Be Pinkie Pie.")
    monkeypatch.setattr(pipeline, "CanonPinkieRetriever", _Retriever)
    monkeypatch.setattr(pipeline, "load_qwen35_base", lambda **_k: (object(), _ChatTok()))
    monkeypatch.setattr(pipeline, "generate_batch_text", lambda _m, _t, prompts, **_k: ["reply"] * len(prompts))
    monkeypatch.setattr(pipeline, "load_gemma4_judge", lambda **_k: (object(), object()))
    monkeypatch.setattr(pipeline, "Gemma4Judge", _Judge)
    monkeypatch.setattr(pipeline, "extract_persona_vectors", _fake_extract)
    monkeypatch.setattr(pipeline, "release_gpu_memory", lambda *_a: None)

    pipeline.cmd_extract_persona_vectors(argparse.Namespace(n_pairs=3))

    for kw in captured:  # Pinkie and Twilight extractions share the neutral negatives
        assert all(f"<|im_start|>system\n{NEUTRAL_ASSISTANT_SYSTEM_PROMPT}" in p for p in kw["neg_prompts"])
        assert all("<|im_start|>system" in p for p in kw["pos_prompts"])
    meta = json.loads((paths.results_dir / "persona_vectors_summary.json").read_text())
    assert meta["filter_fallback"] is True and meta["negative_system_prompt"] == NEUTRAL_ASSISTANT_SYSTEM_PROMPT


def test_persona_vector_filter_fallback_is_recorded() -> None:
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=64, hidden_size=8, intermediate_size=16, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2,
    )).eval()

    class _Tok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(c) % 64 for c in text]

    prompts, resps = [f"p{i}" for i in range(5)], [f"r{i}!" for i in range(5)]
    all_fail = extract_persona_vectors(
        model, _Tok(), prompts, resps, prompts, resps, pos_scores=[1.0] * 5, neg_scores=[5.0] * 5,
    )
    assert all_fail["filter_fallback"] is True and all_fail["pairs_passing_filter"] == 0
    assert all_fail["effective_pair_count"] == 5
    all_pass = extract_persona_vectors(
        model, _Tok(), prompts, resps, prompts, resps, pos_scores=[5.0] * 5, neg_scores=[1.0] * 5,
    )
    assert all_pass["filter_fallback"] is False and all_pass["pairs_passing_filter"] == 5
