"""
Canonical My Little Pony: Friendship is Magic transcript ingestion and leak-free episode splitting.

Global context:
    Downloads and validates `clean_dialog.csv` (36,859 rows across 197 episodes; 2,833 Pinkie Pie
    lines + full Mane-6 dialogue), removes stage-direction brackets while preserving expressive
    Pinkie punctuation, and creates strict episode-grouped 80/10/10 train/val/test splits so that
    canon RAG retrieval, naive transcript SFT (`B3_script_sft`), stylometric classifiers, and
    held-out canonical perplexity share ZERO episodes across splits.

Grounded in:
    - SmilodonCub/DATA607 clean_dialog.csv:
      https://raw.githubusercontent.com/SmilodonCub/DATA607/master/my-little-pony-transcript/clean_dialog.csv
    - Grouped-split anti-leakage best practice: Lones (2021), https://arxiv.org/abs/2108.02497
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import urllib.request
from pathlib import Path
from typing import Any


# Canonical Mane-6 character roster used for the Mane-6 stylometric authorship classifier.
MANE_SIX = (
    "Pinkie Pie",
    "Twilight Sparkle",
    "Rainbow Dash",
    "Applejack",
    "Rarity",
    "Fluttershy",
)

# Regex stripping theatrical stage directions like `[deep gasp]` or `(laughing)` while keeping text.
_STAGE_DIR_RE = re.compile(r"\[[^\]]*\]|\([^\)]*\)")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_utterance(text: str) -> str:
    """
    Strip bracketed theatrical stage directions while preserving expressive punctuation and casing.

    Local explanation:
        Pinkie Pie's voice relies heavily on exclamation marks, repeated interjections, and
        expressive emphasis; we remove only `[stage directions]` and collapse extra whitespace.
    """
    cleaned = _STAGE_DIR_RE.sub(" ", text or "")
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file for reproducible data manifests."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_mlp_csv(url: str, dest_path: Path) -> Path:
    """Download `clean_dialog.csv` idempotently into `D:\\AI\\...\\data`."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if not dest_path.exists() or dest_path.stat().st_size == 0:
        urllib.request.urlretrieve(url, dest_path)
    return dest_path


def load_mlp_rows(csv_path: Path) -> list[dict[str, str]]:
    """Parse `clean_dialog.csv` rows with cleaned dialogue text and normalized speaker names."""
    rows: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            title = (row.get("title") or "").strip()
            pony = (row.get("pony") or "").strip()
            raw_dialog = (row.get("dialog") or "").strip()
            cleaned = clean_utterance(raw_dialog)
            if not title or not pony or not cleaned:
                continue
            rows.append(
                {
                    "row_id": str(idx),
                    "episode": title,
                    "writer": (row.get("writer") or "").strip(),
                    "pony": pony,
                    "dialog": cleaned,
                    "raw_dialog": raw_dialog,
                }
            )
    return rows


def split_episodes(
    episodes: list[str],
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> dict[str, list[str]]:
    """
    Partition sorted unique episode titles into strictly disjoint train/val/test sets.

    Local explanation:
        Sorts episodes alphabetically before deterministic shuffling with `random.Random(seed)`
        so splits are OS-independent and invariant to CSV row ordering.
    """
    unique_eps = sorted(set(episodes))
    rng = random.Random(seed)
    rng.shuffle(unique_eps)

    n = len(unique_eps)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))

    train_eps = sorted(unique_eps[:n_train])
    val_eps = sorted(unique_eps[n_train : n_train + n_val])
    test_eps = sorted(unique_eps[n_train + n_val :])

    # Hard anti-leakage assertion: pairwise intersections MUST be empty.
    assert set(train_eps).isdisjoint(val_eps)
    assert set(train_eps).isdisjoint(test_eps)
    assert set(val_eps).isdisjoint(test_eps)
    assert len(train_eps) + len(val_eps) + len(test_eps) == n

    return {"train": train_eps, "val": val_eps, "test": test_eps}


def build_script_sft_pairs(
    rows: list[dict[str, str]],
    allowed_episodes: set[str],
    min_words: int = 4,
) -> list[dict[str, Any]]:
    """
    Construct `(preceding_utterance -> Pinkie Pie utterance)` pairs strictly from `allowed_episodes`.

    Global context:
        Used ONLY for the naive transcript baseline `B3_script_sft` (passing `train_episodes`).
        Captures authentic show dialogue transitions without leaking validation or test episodes.
    """
    pairs: list[dict[str, Any]] = []
    for i in range(1, len(rows)):
        prev_r = rows[i - 1]
        cur_r = rows[i]
        if cur_r["episode"] not in allowed_episodes:
            continue
        if prev_r["episode"] != cur_r["episode"]:
            continue
        if cur_r["pony"] == "Pinkie Pie" and prev_r["pony"] != "Pinkie Pie":
            if len(cur_r["dialog"].split()) >= min_words and len(prev_r["dialog"].split()) >= 2:
                pairs.append(
                    {
                        "episode": cur_r["episode"],
                        "prev_speaker": prev_r["pony"],
                        "prompt": prev_r["dialog"],
                        "response": cur_r["dialog"],
                    }
                )
    return pairs


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Write a list of dicts as UTF-8 JSON Lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def prepare_mlp_corpus(
    csv_url: str,
    data_dir: Path,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> dict[str, Any]:
    """
    End-to-end MLP corpus preparation producing episode-grouped JSONL datasets and SHA-256 manifest.

    Local explanation:
        Outputs:
        - `mlp_episode_splits.json`: manifest with SHA-256 checksum & exact episode assignments.
        - `pinkie_train_canon.jsonl` / `val` / `test`: Pinkie Pie utterances per split.
        - `mane6_train.jsonl` / `val` / `test`: Mane-6 utterances for stylometric classifiers.
        - `b3_script_sft_train.jsonl`: strictly train-episode dialogue pairs for `B3_script_sft`.
    """
    csv_path = download_mlp_csv(csv_url, data_dir / "clean_dialog.csv")
    rows = load_mlp_rows(csv_path)

    episodes = [r["episode"] for r in rows]
    ep_splits = split_episodes(episodes, train_ratio=train_ratio, val_ratio=val_ratio, seed=seed)
    ep_to_split = {
        ep: split_name for split_name, ep_list in ep_splits.items() for ep in ep_list
    }

    pinkie_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    mane6_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for r in rows:
        sp = ep_to_split[r["episode"]]
        if r["pony"] == "Pinkie Pie":
            pinkie_by_split[sp].append(r)
        if r["pony"] in MANE_SIX:
            mane6_by_split[sp].append(
                {
                    "episode": r["episode"],
                    "label": r["pony"],
                    "is_pinkie": int(r["pony"] == "Pinkie Pie"),
                    "text": r["dialog"],
                }
            )

    for sp in ("train", "val", "test"):
        _write_jsonl(data_dir / f"pinkie_{sp}_canon.jsonl", pinkie_by_split[sp])
        _write_jsonl(data_dir / f"mane6_{sp}.jsonl", mane6_by_split[sp])

    # Build naive script-SFT pairs strictly from `train_episodes`.
    sft_pairs = build_script_sft_pairs(rows, allowed_episodes=set(ep_splits["train"]))
    _write_jsonl(data_dir / "b3_script_sft_train.jsonl", sft_pairs)

    manifest = {
        "source_url": csv_url,
        "csv_sha256": sha256_file(csv_path),
        "seed": seed,
        "total_rows": len(rows),
        "total_episodes": len(set(episodes)),
        "episode_splits": ep_splits,
        "counts": {
            "episodes": {k: len(v) for k, v in ep_splits.items()},
            "pinkie_lines": {k: len(v) for k, v in pinkie_by_split.items()},
            "mane6_lines": {k: len(v) for k, v in mane6_by_split.items()},
            "b3_script_sft_train_pairs": len(sft_pairs),
        },
    }
    manifest_path = data_dir / "mlp_episode_splits.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
