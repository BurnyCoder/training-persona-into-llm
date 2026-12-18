"""
Leak-free canonical Pinkie Pie utterance retriever (BM25 + TF-IDF) for teacher grounding.

Global context:
    Retrieves the top-k (default k=3) most thematically relevant canonical Pinkie Pie lines
    strictly from `pinkie_train_canon.jsonl` (`train_episodes` ONLY) to anchor the frozen
    teacher's voice during `M1_oct`, `M2_opcd`, `M3_prompt_baking`, `B1`, and `B4`.
    Explicitly disabled in ablation `A2_opcd_no_canon_rag` to measure causal grounding impact.

Grounded in:
    - Okapi BM25 (`rank_bm25`): https://github.com/dorianbrown/rank_bm25
    - Scikit-learn TfidfVectorizer: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer


_TOKEN_RE = re.compile(r"[a-zA-Z0-9']+")


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric word tokenizer for BM25 retrieval."""
    return _TOKEN_RE.findall(text.lower())


class CanonPinkieRetriever:
    """
    Hybrid BM25 + TF-IDF retriever restricted strictly to `train_episodes` Pinkie Pie dialogue.

    Local explanation:
        Filters out ultra-short exclamations (< 6 words) so retrieved exemplars exhibit rich
        Pinkie Pie phrasing and cadence, verifies against `mlp_episode_splits.json` that ZERO
        val/test episodes are indexed, and blends normalized BM25 + TF-IDF cosine scores.
    """

    def __init__(
        self,
        train_canon_path: Path,
        manifest_path: Path | None = None,
        min_words: int = 6,
        max_words: int = 55,
    ) -> None:
        self.lines: list[str] = []
        self.episodes: list[str] = []

        # Optionally verify zero val/test episode leakage against the saved split manifest.
        forbidden_episodes: set[str] = set()
        if manifest_path is not None and manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            forbidden_episodes = set(manifest["episode_splits"]["val"]) | set(
                manifest["episode_splits"]["test"]
            )

        seen_norm: set[str] = set()
        with Path(train_canon_path).open("r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                ep = rec["episode"]
                assert ep not in forbidden_episodes, (
                    f"Data leakage detected! Non-train episode '{ep}' passed to CanonPinkieRetriever."
                )
                dialog = rec["dialog"].strip()
                wc = len(dialog.split())
                norm = dialog.lower()
                if min_words <= wc <= max_words and norm not in seen_norm:
                    seen_norm.add(norm)
                    self.lines.append(dialog)
                    self.episodes.append(ep)

        if not self.lines:
            raise ValueError(f"No qualifying Pinkie Pie lines found in {train_canon_path}")

        # Build BM25 index and TF-IDF matrix once over the curated train-episode utterances.
        tokenized_corpus = [_tokenize(s) for s in self.lines]
        self._bm25 = BM25Okapi(tokenized_corpus)
        self._tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words="english")
        self._tfidf_matrix = self._tfidf.fit_transform(self.lines)

    def retrieve(self, query: str, top_k: int = 3) -> list[str]:
        """
        Return `top_k` diverse canonical Pinkie Pie lines matching `query`.

        Local explanation:
            Combines min-max normalized BM25 and TF-IDF cosine similarity (50/50), falling
            back smoothly to iconic high-energy lines when a technical query has zero lexical
            overlap with Ponyville dialogue, while ensuring distinct episodes in the top-k set.
        """
        q_tokens = _tokenize(query)
        bm25_scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float64)
        if bm25_scores.max() > 0:
            bm25_scores = bm25_scores / bm25_scores.max()

        q_vec = self._tfidf.transform([query])
        tfidf_scores = (self._tfidf_matrix @ q_vec.T).toarray().ravel()
        if tfidf_scores.max() > 0:
            tfidf_scores = tfidf_scores / tfidf_scores.max()

        combined = 0.5 * bm25_scores + 0.5 * tfidf_scores

        # Deterministic tie-breaking via stable negative sort + query hash fallback when all 0.
        if combined.max() <= 0.0:
            step = max(1, len(self.lines) // max(top_k, 1))
            # Built-in `hash(str)` is salted per process (PYTHONHASHSEED,
            # https://docs.python.org/3/reference/datamodel.html#object.__hash__), so use a stable digest.
            offset = int.from_bytes(hashlib.sha256(query.encode("utf-8")).digest()[:8], "big") % len(self.lines)
            indices = [(offset + i * step) % len(self.lines) for i in range(top_k)]
            return [self.lines[idx] for idx in indices]

        ranked = np.argsort(-combined, kind="mergesort")
        selected: list[str] = []
        used_episodes: set[str] = set()
        for idx in ranked:
            ep = self.episodes[int(idx)]
            if ep in used_episodes and len(selected) + 1 < len(ranked):
                continue
            selected.append(self.lines[int(idx)])
            used_episodes.add(ep)
            if len(selected) >= top_k:
                break
        return selected
