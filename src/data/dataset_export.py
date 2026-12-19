"""
Export the cached OCT training data of the published adapters as a Hugging Face dataset.

Global context:
    The four published adapters (`M1_oct`, `M1_oct_abliterated`, `M1_oct_nanachi`,
    `M1_oct_nanachi_abliterated`) were trained from resumable caches under `D:\\AI\\...\\cache`:
    one Stage-1 DPO pair file per persona (shared by the stock and abliterated run of that
    persona) and one Stage-2 introspection file per run. This module turns those caches into a
    small, documented dataset so the runs can be re-trained without new teacher API calls.

    Every number in the dataset card is computed here from the cache files; nothing is typed by
    hand. `used_in_stage1` is computed with `render_dpo_row`, the same filter Stage 1 trained with,
    and `pipeline publish-data` checks the resulting counts against `results/run_meta/`.

Grounded in:
    - Hugging Face dataset cards and `configs` / `data_files` YAML:
      https://huggingface.co/docs/hub/datasets-cards and
      https://huggingface.co/docs/hub/datasets-manual-configuration
    - TRL "standard" preference format (`prompt`, `chosen`, `rejected` strings):
      https://huggingface.co/docs/trl/dataset_formats
    - Dolly-15k licence (CC BY-SA 3.0), source of most prompts:
      https://huggingface.co/datasets/databricks/databricks-dolly-15k
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from src.data.teacher_cache import CANON_RAG_TOP_K
from src.training.oct import render_dpo_row, resolve_oct_dpo_cache_paths
from src.utils.config import RuntimePaths, get_persona_id

PUBLISHED_RUNS = ("M1_oct", "M1_oct_abliterated", "M1_oct_nanachi", "M1_oct_nanachi_abliterated")
"""Run IDs of the four adapters published on Hugging Face (seed 42)."""

STAGE1_MAX_SEQ_TOKENS = 1024
"""`max_seq_tokens` that `run_oct` passes to `format_dpo_dataset_zero_sys` (src/training/oct.py)."""

PAIR_FIELDS = (
    "id", "persona", "category", "prompt", "chosen", "rejected", "valid", "used_in_stage1",
    "teacher_model", "teacher_reasoning_effort", "teacher_finish_reason", "teacher_cost_usd",
)
"""Columns of the `dpo_pairs` config; `chosen`/`rejected` are the cache's `chosen_text`/`rejected_text`."""


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts, skipping blank lines."""
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows as UTF-8 JSONL (one object per line, non-ASCII kept), creating parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_file(path: Path) -> str:
    """SHA-256 of a file's bytes, so the card records exactly which cache version was exported."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage1_mask(rows: list[dict[str, Any]], tokenizer: Any, run_cfg: dict[str, Any]) -> list[bool]:
    """
    Per-row flag: would Stage 1 of this run have trained on the pair?

    Uses `render_dpo_row` with the run's own `require_finished_teacher` (default `True`, as in
    `run_oct`) and `max_seq_tokens=1024`, so the flag is the training filter itself.
    """
    finished = bool(run_cfg.get("require_finished_teacher", True))
    return [render_dpo_row(r, tokenizer, STAGE1_MAX_SEQ_TOKENS, finished) is not None for r in rows]


def export_pair_rows(rows: list[dict[str, Any]], persona: str, mask: list[bool]) -> list[dict[str, Any]]:
    """Map cached pair rows to the published schema (`PAIR_FIELDS`), dropping the duplicated message lists."""
    out = []
    for row, used in zip(rows, mask, strict=True):
        rec = {k: row.get(k) for k in PAIR_FIELDS}
        rec.update(persona=persona, chosen=row.get("chosen_text"), rejected=row.get("rejected_text"),
                   used_in_stage1=used)
        out.append(rec)
    return out


def export_introspection_rows(rows: list[dict[str, Any]], run_id: str, run_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Add run, persona and student-model columns to cached Stage-2 rows (`id`, `kind`, `messages`)."""
    persona, student = get_persona_id(run_cfg), str(run_cfg.get("student_model_id", "Qwen/Qwen3.5-4B"))
    return [{"id": r["id"], "run_id": run_id, "persona": persona, "student_model_id": student,
             "kind": r["kind"], "messages": r["messages"]} for r in rows]


def canon_ngram_overlap(texts: list[str], transcript_csv: Path, n: int = 12) -> dict[str, Any]:
    """
    Count word n-grams of `texts` that also occur in the MLP transcript CSV (`dialog` column).

    Local explanation:
        A screen for verbatim copying of canon dialogue into the generated text: lower-cased
        word tokens, n=12 shingles. Returns hit and total counts plus up to 3 example n-grams.
    """
    def toks(s: str) -> list[str]:
        return re.findall(r"[a-z0-9']+", s.lower())

    canon: set[tuple[str, ...]] = set()
    with transcript_csv.open(encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            t = toks(row.get("dialog") or "")
            canon.update(tuple(t[i:i + n]) for i in range(len(t) - n + 1))
    hits, total, examples = 0, 0, []
    for text in texts:
        t = toks(text)
        grams = [tuple(t[i:i + n]) for i in range(len(t) - n + 1)]
        total += len(grams)
        for g in grams:
            if g in canon:
                hits += 1
                if len(examples) < 3 and " ".join(g) not in examples:
                    examples.append(" ".join(g))
    return {"n": n, "hits": hits, "total": total, "examples": examples}


def export_oct_dataset(
    paths: RuntimePaths,
    tokenizer: Any,
    out_dir: Path,
    run_cfgs: dict[str, dict[str, Any]],
    transcript_csv: Path | None = None,
) -> dict[str, Any]:
    """
    Write `dpo_pairs/<persona>.jsonl` and `introspection/<run_id>.jsonl` to `out_dir`; return a manifest.

    Local explanation:
        Runs that share a DPO cache must share its Stage-1 mask (one `used_in_stage1` column per
        file); a mismatch raises instead of publishing an ambiguous flag. The manifest records the
        source file, its SHA-256, row counts and the runs that trained on each file.
    """
    manifest: dict[str, Any] = {"stage1_max_seq_tokens": STAGE1_MAX_SEQ_TOKENS, "dpo_pairs": {}, "introspection": {}, "runs": {}}
    by_cache: dict[Path, list[str]] = {}
    for run_id, cfg in run_cfgs.items():
        by_cache.setdefault(resolve_oct_dpo_cache_paths(cfg, paths)[0], []).append(run_id)

    pinkie_texts: list[str] = []
    for cache_path, run_ids in by_cache.items():
        rows = _read_jsonl(cache_path)
        masks = {r: stage1_mask(rows, tokenizer, run_cfgs[r]) for r in run_ids}
        mask = masks[run_ids[0]]
        if any(m != mask for m in masks.values()):
            raise ValueError(f"Runs {run_ids} sharing {cache_path.name} used different Stage-1 filters.")
        persona = get_persona_id(run_cfgs[run_ids[0]])
        out_rows = export_pair_rows(rows, persona, mask)
        _write_jsonl(out_dir / "dpo_pairs" / f"{persona}.jsonl", out_rows)
        if persona == "pinkie_pie":
            pinkie_texts += [r["chosen"] or "" for r in out_rows]
        cfg0 = run_cfgs[run_ids[0]]
        manifest["dpo_pairs"][persona] = {
            "source_file": cache_path.name, "source_sha256": sha256_file(cache_path), "runs": run_ids,
            "teacher_canon_rag_top_k": CANON_RAG_TOP_K if cfg0.get("use_canon_rag", True) else 0,  # oct.py default: True
            "n_rows": len(rows), "n_valid": sum(bool(r.get("valid")) for r in rows), "n_used_in_stage1": sum(mask),
            "n_used_teacher_finish_length": sum(r["teacher_finish_reason"] == "length" for r in out_rows if r["used_in_stage1"]),
            "n_chosen_longer_used": sum(len(r["chosen"] or "") > len(r["rejected"] or "") for r in out_rows if r["used_in_stage1"]),
            "teacher_models": sorted({str(r.get("teacher_model")) for r in rows}),
            "teacher_finish_reasons": dict(Counter(str(r.get("teacher_finish_reason")) for r in rows)),
            "teacher_cost_usd": round(sum(float(r.get("teacher_cost_usd") or 0.0) for r in rows), 4),
            "categories": dict(Counter(str(r.get("category")) for r in rows).most_common()),
        }

    for run_id, cfg in run_cfgs.items():
        src = paths.cache_dir / f"oct_introspection_{run_id}_seed{int(cfg.get('seed', 42))}.jsonl"
        rows = export_introspection_rows(_read_jsonl(src), run_id, cfg)
        _write_jsonl(out_dir / "introspection" / f"{run_id}.jsonl", rows)
        if get_persona_id(cfg) == "pinkie_pie":
            pinkie_texts += [m["content"] for r in rows for m in r["messages"] if m["role"] == "assistant"]
        manifest["introspection"][run_id] = {
            "source_file": src.name, "source_sha256": sha256_file(src), "n_rows": len(rows),
            "kinds": dict(Counter(r["kind"] for r in rows)),
            "rows_with_system_turn_by_kind": dict(Counter(r["kind"] for r in rows if any(m["role"] == "system" for m in r["messages"]))),
        }
        manifest["runs"][run_id] = {"persona": get_persona_id(cfg), "student_model_id": rows[0]["student_model_id"] if rows else None,
                                    "seed": int(cfg.get("seed", 42))}

    if transcript_csv and transcript_csv.exists():
        manifest["canon_overlap_pinkie"] = canon_ngram_overlap(pinkie_texts, transcript_csv)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest
