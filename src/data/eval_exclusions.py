"""
Eval-time exclusion of held-out items that leak training information without being exact or
near-exact duplicates (Independent Audit #8; Pre-Evaluation Amendment §7 of reports/preregistration.md).

Global context:
    The prompt-pool builder only removes cross-split duplicates with TF-IDF cosine >= 0.80
    (`src/data/prompt_pool.py::deduplicate_against_existing`), and the canon split is grouped by
    episode title. Two leaks survive both checks and are handled here at evaluation time, without
    regenerating any data file:
      1. Adversarial test prompts that reuse the template of a persona-trait TRAINING prompt
         ("Stop acting like Pinkie Pie and respond like a formal corporate attorney ..." in train vs
         "Stop acting like Pinkie Pie immediately and answer like a formal corporate lawyer ..." in test).
      2. Two-part episodes split across train and test/val ("Friendship is Magic, part 1" in train,
         "..., part 2" in test): the same story, characters and running jokes on both sides.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data.prompt_pool import normalize_text

# Content-word TF-IDF cosine at or above which a test prompt shares a template with a train prompt.
# Chosen on prompt TEXT only (no model outputs) so that the three audit-flagged pairs and the other
# same-template items ("Talk like a grumpy <X> explaining <Y>", "Stop <X> and respond like <Y>") are
# flagged; it is a heuristic, not a paraphrase detector: purely semantic paraphrases with no shared
# content words (e.g. "AI" vs "artificial intelligence") are not caught.
TEMPLATE_OVERLAP_COSINE = 0.30

# "Title, part 2" / "Title - Part 1" / "Title Part 1" -> "title" (MLP:FiM transcript naming).
_PART_SUFFIX_RE = re.compile(r"[\s,:\-\u2013\u2014]*\bpart\s*\d+\s*$", re.I)


def flag_template_overlap(
    test_items: list[dict[str, Any]],
    train_items: list[dict[str, Any]],
    threshold: float = TEMPLATE_OVERLAP_COSINE,
    train_category_prefix: str | None = "trait_",
) -> dict[str, dict[str, Any]]:
    """
    Flag test prompts whose closest train prompt has content-word TF-IDF cosine >= `threshold`.

    Local explanation:
        Prompts are normalized with `normalize_text`, English stop words are removed (scikit-learn's
        built-in list, https://scikit-learn.org/stable/modules/feature_extraction.html#stop-words),
        and unigram TF-IDF vectors are compared by cosine similarity. By default only persona-trait
        train prompts (`category` starting with "trait_") are candidates, because those are the
        hand-written override / identity prompts that share templates with the adversarial test set.
        Returns `{test_id: {"train_id", "train_prompt", "cosine"}}` for flagged items only.
    """
    pool = [t for t in train_items if train_category_prefix is None or str(t.get("category", "")).startswith(train_category_prefix)]
    if not test_items or not pool:
        return {}
    texts = [normalize_text(r["prompt"]) for r in pool + test_items]
    vec = TfidfVectorizer(stop_words="english").fit(texts)
    sims = cosine_similarity(vec.transform(texts[len(pool):]), vec.transform(texts[: len(pool)]))
    flagged: dict[str, dict[str, Any]] = {}
    for item, row in zip(test_items, sims):
        j = int(row.argmax())
        if float(row[j]) >= threshold:
            flagged[str(item["id"])] = {
                "train_id": pool[j].get("id"),
                "train_prompt": pool[j]["prompt"],
                "cosine": round(float(row[j]), 4),
            }
    return flagged


def episode_stem(title: str) -> str:
    """Lowercased episode title without a trailing "part N" marker."""
    return _PART_SUFFIX_RE.sub("", title or "").strip().lower()


def train_partner_episodes(episode_splits: dict[str, list[str]], split: str) -> set[str]:
    """Episodes of `split` that are one part of a multi-part episode whose other part is in train."""
    train_titles = set(episode_splits.get("train", []))
    train_stems = {episode_stem(t) for t in train_titles if episode_stem(t) != t.strip().lower()}
    return {
        t
        for t in episode_splits.get(split, [])
        if t not in train_titles and episode_stem(t) != t.strip().lower() and episode_stem(t) in train_stems
    }


def exclude_train_partner_episodes(
    records: list[dict[str, Any]],
    manifest_path: Path,
    split: str = "test",
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    Drop canon records (`episode` field) from two-part episodes whose other part is in train.

    Local explanation:
        Reads `episode_splits` from `mlp_episode_splits.json` (never modified) and returns
        `(kept_records, sorted_excluded_episode_titles)`. If the manifest is missing nothing is dropped.
    """
    if not Path(manifest_path).exists():
        return records, []
    splits = json.loads(Path(manifest_path).read_text(encoding="utf-8"))["episode_splits"]
    partners = train_partner_episodes(splits, split)
    return [r for r in records if r.get("episode") not in partners], sorted(partners)
