"""
Tests for the training-data export (`src/data/dataset_export.py`) and its dataset card.

Global context:
    The published dataset claims that `used_in_stage1` marks exactly the pairs Stage 1 trained on
    and that every card number comes from the export manifest. These tests pin both claims on
    small synthetic caches with the character-level `MockQwen35Tokenizer` (no model download).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.data.dataset_export import canon_ngram_overlap, export_oct_dataset
from src.reporting.hf_publish import write_dataset_card
from src.training.oct import format_dpo_dataset_zero_sys, render_dpo_row
from tests.test_oct_and_trl_compat import MockQwen35Tokenizer


def _pair(i: int, chosen: str = "Okie dokie!", rejected: str = "Sure.", valid: bool = True, cat: str = "dolly_open_qa") -> dict:
    """One cached Stage-1 row in the format written by `src/data/teacher_cache.py`."""
    return {
        "id": f"train_{i:04d}", "category": cat, "prompt": f"Question {i}?", "chosen_text": chosen,
        "rejected_text": rejected, "valid": valid, "teacher_model": "qwen/qwen4-35b-a3b",
        "teacher_reasoning_effort": "low", "teacher_finish_reason": "stop", "teacher_cost_usd": 0.001,
        "chosen": [{"role": "user", "content": f"Question {i}?"}, {"role": "assistant", "content": chosen}],
        "rejected": [{"role": "user", "content": f"Question {i}?"}, {"role": "assistant", "content": rejected}],
    }


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_render_dpo_row_applies_the_stage1_filter() -> None:
    """Invalid, empty and over-length pairs are dropped; `format_dpo_dataset_zero_sys` keeps the rest."""
    tok = MockQwen35Tokenizer()
    rows = [_pair(0), _pair(1, valid=False), _pair(2, rejected=""), _pair(3, chosen="x" * 2000)]
    kept = [render_dpo_row(r, tok, 1024) is not None for r in rows]
    assert kept == [True, False, False, False]
    ds = format_dpo_dataset_zero_sys(rows, tok, max_seq_tokens=1024)
    assert len(ds) == 1 and ds[0]["chosen"].endswith(tok.eos_token)
    assert "<|im_start|>system" not in ds[0]["prompt"]


@pytest.fixture()
def cache(tmp_path: Path) -> SimpleNamespace:
    """A cache folder with one shared Pinkie pair file and two introspection files."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    _write(cache_dir / "pairs.jsonl", [_pair(0), _pair(1, valid=False), _pair(2, chosen="y" * 2000), _pair(3, cat="trait_x")])
    intro = [
        {"id": "refl_0", "kind": "self_reflection", "messages": [{"role": "user", "content": "Who are you?"}, {"role": "assistant", "content": "Pinkie!"}]},
        {"id": "chat_0", "kind": "mirror_pool_free", "messages": [{"role": "system", "content": "You are Pinkie Pie."}, {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hi!"}]},
    ]
    for run in ("A", "B"):
        _write(cache_dir / f"oct_introspection_{run}_seed42.jsonl", intro)
    cfg = {"dpo_cache_filename": "pairs.jsonl", "require_finished_teacher": False, "seed": 42, "use_canon_rag": True, "canon_rag_top_k": 3}
    return SimpleNamespace(paths=SimpleNamespace(cache_dir=cache_dir), out=tmp_path / "out",
                           cfgs={"A": dict(cfg), "B": dict(cfg, student_model_id="org/abliterated")})


def test_export_marks_stage1_rows_and_counts(cache: SimpleNamespace) -> None:
    """Shared pair file is written once; manifest counts match the rows and the Stage-1 filter."""
    m = export_oct_dataset(cache.paths, MockQwen35Tokenizer(), cache.out, cache.cfgs)
    rows = [json.loads(line) for line in (cache.out / "dpo_pairs" / "pinkie_pie.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["used_in_stage1"] for r in rows] == [True, False, False, True]
    assert set(rows[0]) == {"id", "persona", "category", "prompt", "chosen", "rejected", "valid", "used_in_stage1",
                            "teacher_model", "teacher_reasoning_effort", "teacher_finish_reason", "teacher_cost_usd"}
    p = m["dpo_pairs"]["pinkie_pie"]
    assert (p["n_rows"], p["n_valid"], p["n_used_in_stage1"], p["runs"]) == (4, 3, 2, ["A", "B"])
    assert p["teacher_canon_rag_top_k"] == 3 and p["categories"]["trait_x"] == 1
    assert m["introspection"]["B"]["rows_with_system_turn_by_kind"] == {"mirror_pool_free": 1}
    assert m["runs"]["B"]["student_model_id"] == "org/abliterated"
    assert json.loads((cache.out / "manifest.json").read_text(encoding="utf-8")) == m


def test_export_rejects_runs_with_different_filters(cache: SimpleNamespace) -> None:
    """Runs sharing a pair file must share one `used_in_stage1` column."""
    cache.cfgs["B"]["require_finished_teacher"] = True
    cache.paths.cache_dir.joinpath("pairs.jsonl").write_text(
        json.dumps(dict(_pair(0), teacher_finish_reason="length")) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="different Stage-1 filters"):
        export_oct_dataset(cache.paths, MockQwen35Tokenizer(), cache.out, cache.cfgs)


def test_canon_overlap_counts_shared_ngrams(tmp_path: Path) -> None:
    """A copied 12-word line is found; unrelated text is not."""
    csv_path = tmp_path / "dialog.csv"
    line = "cross my heart and hope to fly stick a cupcake in my eye"
    csv_path.write_text(f"title,writer,pony,dialog\nep,w,Pinkie Pie,{line}\n", encoding="utf-8")
    other = "one two three four five six seven eight nine ten eleven twelve"  # 12 words: 1 gram, no hit
    ov = canon_ngram_overlap([line, other], csv_path)
    assert (ov["hits"], ov["total"]) == (2, 3) and ov["examples"][0] == " ".join(line.split()[:12])


def test_dataset_card_numbers_come_from_manifest(cache: SimpleNamespace) -> None:
    """The card lists every split in YAML and states the manifest's counts, not typed numbers."""
    m = export_oct_dataset(cache.paths, MockQwen35Tokenizer(), cache.out, cache.cfgs)
    card = write_dataset_card(cache.out, m, "user/data", audit=None).read_text(encoding="utf-8")
    assert "license: cc-by-sa-3.0" in card
    for split in ("dpo_pairs/pinkie_pie.jsonl", "introspection/A.jsonl", "introspection/B.jsonl"):
        assert f"path: {split}" in card
    assert "| `dpo_pairs` / `pinkie_pie` | 4 | 3 | 2 |" in card
    assert "pinkie_pie: 1)" in card and "pinkie_pie prompts also included 3 retrieved transcript lines" in card
    assert "2 of 2 keep the short, trait-free system prompt" in card and "(0 rows carry a system turn)" in card
    assert "None" not in card
