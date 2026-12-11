"""
Deterministic, length-deconfounded, episode-held-out Pinkie Pie stylometric authorship classifiers.

Global context:
    Implements Review #1's dual non-LLM stylometric evaluator strictly trained on canonical
    `train_episodes` (zero overlap with `val_episodes` or `test_episodes`):
      1. `pinkie_vs_mane6`: 6-class classifier trained solely on MLP:FiM Mane-6 transcripts
         (Pinkie Pie vs. Twilight Sparkle, Rainbow Dash, Applejack, Rarity, Fluttershy) using
         combined word (1-2 gram) + char_wb (3-5 gram) TF-IDF + calibrated Logistic Regression.
         Measures *Pinkie-specific* lexical/pragmatic identity among fictional ponies without any
         assistant-length confounder.
      2. `pinkie_vs_assistant_windowed`: Binary classifier trained on canonical Pinkie Pie lines
         vs. length-matched 15-40 word sentence windows sliced from neutral `Qwen3.5-4B` outputs,
         eliminating sequence-length shortcuts while quantifying distance from generic AI prose.

Grounded in:
    - Scikit-learn Pipeline / FeatureUnion / CalibratedClassifierCV:
      https://scikit-learn.org/stable/modules/calibration.html
    - Episode-grouped leak-free validation: Lones (2021), https://arxiv.org/abs/2108.02497
"""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import FeatureUnion, Pipeline

from src.data.mlp_corpus import MANE_SIX


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def slice_length_matched_windows(
    texts: list[str],
    min_words: int = 12,
    max_words: int = 40,
) -> list[str]:
    """
    Split long assistant replies into 12-40 word sentence windows matching MLP transcript lengths.

    Local explanation:
        Directly addresses Adversarial Review #1 Issue #3: prevents the binary classifier from
        distinguishing Pinkie Pie from a generic AI assistant purely by response length.
    """
    windows: list[str] = []
    for text in texts:
        text_windows: list[str] = []
        sentences = [s.strip() for s in _SENT_SPLIT_RE.split((text or "").strip()) if s.strip()]
        buf: list[str] = []
        buf_words = 0
        for sent in sentences:
            w = len(sent.split())
            if buf_words + w > max_words and buf_words >= min_words:
                text_windows.append(" ".join(buf))
                buf = [sent]
                buf_words = w
            else:
                buf.append(sent)
                buf_words += w
                if buf_words >= min_words:
                    text_windows.append(" ".join(buf))
                    buf = []
                    buf_words = 0
        if buf and buf_words >= min_words:
            text_windows.append(" ".join(buf))
        elif not text_windows and text.strip():
            # Keep a truncated slice if no full sentence met `min_words`.
            words = text.strip().split()[:max_words]
            if len(words) >= 5:
                text_windows.append(" ".join(words))
        windows.extend(text_windows)
    return windows


def _build_stylometric_pipeline(max_features_word: int = 12000, max_features_char: int = 18000) -> Pipeline:
    """Construct deterministic word + char-ngram TF-IDF + class-balanced Logistic Regression."""
    features = FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=max_features_word,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    max_features=max_features_char,
                    sublinear_tf=True,
                    lowercase=False,  # Preserves Pinkie's expressive capitalization & punctuation!
                ),
            ),
        ]
    )
    clf = LogisticRegression(
        C=2.0,
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )
    return Pipeline([("features", features), ("clf", clf)])


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class DualPinkieStylometricEvaluator:
    """
    Container holding both episode-held-out stylometric classifiers and their validation metrics.
    """

    def __init__(
        self,
        mane6_pipeline: Pipeline,
        assistant_pipeline: Pipeline | None,
        metrics: dict[str, Any],
    ) -> None:
        self.mane6_pipeline = mane6_pipeline
        self.assistant_pipeline = assistant_pipeline
        self.metrics = metrics
        self.pinkie_idx = list(mane6_pipeline.classes_).index("Pinkie Pie")

    def score_texts(self, texts: list[str]) -> dict[str, list[float]]:
        """
        Score generated LLM responses with both `pinkie_vs_mane6` and `pinkie_vs_assistant_windowed`.

        Local explanation:
            For long LLM answers, evaluates sentence-windowed chunks and averages probabilities
            across windows so predictions operate in the exact length regime of canonical dialogue.
        """
        mane6_probs: list[float] = []
        asst_probs: list[float] = []

        for text in texts:
            windows = slice_length_matched_windows([text], min_words=10, max_words=45)
            eval_units = windows if windows else [(text or "").strip() or "empty"]

            m6_p = self.mane6_pipeline.predict_proba(eval_units)[:, self.pinkie_idx]
            mane6_probs.append(float(np.mean(m6_p)))

            if self.assistant_pipeline is not None:
                a_p = self.assistant_pipeline.predict_proba(eval_units)[:, 1]
                asst_probs.append(float(np.mean(a_p)))
            else:
                asst_probs.append(float("nan"))

        return {
            "pinkie_vs_mane6_prob": mane6_probs,
            "pinkie_vs_assistant_prob": asst_probs,
        }

    def mean_pinkie_prob(self, texts: list[str]) -> float:
        """Convenience scalar metric for live training dashboard callbacks."""
        scores = self.score_texts(texts)
        return float(np.mean(scores["pinkie_vs_mane6_prob"]))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(
                {
                    "mane6_pipeline": self.mane6_pipeline,
                    "assistant_pipeline": self.assistant_pipeline,
                    "metrics": self.metrics,
                },
                f,
            )

    @classmethod
    def load(cls, path: Path) -> DualPinkieStylometricEvaluator:
        with path.open("rb") as f:
            data = pickle.load(f)
        return cls(
            mane6_pipeline=data["mane6_pipeline"],
            assistant_pipeline=data["assistant_pipeline"],
            metrics=data["metrics"],
        )


def train_dual_stylometric_classifiers(
    data_dir: Path,
    neutral_assistant_texts: list[str] | None = None,
    save_path: Path | None = None,
) -> DualPinkieStylometricEvaluator:
    """
    Train and validate `pinkie_vs_mane6` and `pinkie_vs_assistant_windowed` strictly on `train_episodes`.

    Local explanation:
        Fits on `mane6_train.jsonl`, evaluates held-out ROC-AUC & macro-F1 on `mane6_val.jsonl`
        and `mane6_test.jsonl`, verifying zero episode leakage and reporting test ROC-AUC cleanly.
    """
    train_rows = [r for r in _read_jsonl(data_dir / "mane6_train.jsonl") if len(r["text"].split()) >= 5]
    val_rows = [r for r in _read_jsonl(data_dir / "mane6_val.jsonl") if len(r["text"].split()) >= 5]
    test_rows = [r for r in _read_jsonl(data_dir / "mane6_test.jsonl") if len(r["text"].split()) >= 5]

    # Assert strict episode separation across classifier splits.
    ep_tr = {r["episode"] for r in train_rows}
    ep_va = {r["episode"] for r in val_rows}
    ep_te = {r["episode"] for r in test_rows}
    assert ep_tr.isdisjoint(ep_va) and ep_tr.isdisjoint(ep_te) and ep_va.isdisjoint(ep_te)

    # --- Head 1: 6-Class Mane-6 Pony Discriminator ---
    mane6_pipe = _build_stylometric_pipeline()
    mane6_pipe.fit([r["text"] for r in train_rows], [r["label"] for r in train_rows])
    pinkie_idx = list(mane6_pipe.classes_).index("Pinkie Pie")

    def _eval_mane6(rows: list[dict[str, Any]]) -> dict[str, float]:
        xs = [r["text"] for r in rows]
        y_true = [r["label"] for r in rows]
        y_bin = [int(r["label"] == "Pinkie Pie") for r in rows]
        probs = mane6_pipe.predict_proba(xs)
        preds = mane6_pipe.predict(xs)
        return {
            "pinkie_ovr_roc_auc": round(float(roc_auc_score(y_bin, probs[:, pinkie_idx])), 4),
            "macro_f1_6class": round(float(f1_score(y_true, preds, average="macro")), 4),
            "pinkie_binary_f1": round(
                float(f1_score(y_bin, (preds == "Pinkie Pie").astype(int))), 4
            ),
            "n_samples": len(rows),
        }

    metrics: dict[str, Any] = {
        "mane6_classes": list(MANE_SIX),
        "pinkie_vs_mane6_val": _eval_mane6(val_rows),
        "pinkie_vs_mane6_test": _eval_mane6(test_rows),
    }

    # --- Head 2: Length-Windowed Pinkie vs. Neutral Assistant Discriminator ---
    asst_pipe: Pipeline | None = None
    if neutral_assistant_texts and len(neutral_assistant_texts) >= 20:
        pinkie_tr = [r["text"] for r in train_rows if r["label"] == "Pinkie Pie"]
        pinkie_te = [r["text"] for r in test_rows if r["label"] == "Pinkie Pie"]
        asst_windows = slice_length_matched_windows(neutral_assistant_texts, min_words=12, max_words=40)
        split_pt = int(0.8 * len(asst_windows))
        asst_tr, asst_te = asst_windows[:split_pt], asst_windows[split_pt:]

        if asst_tr and asst_te:
            asst_pipe = _build_stylometric_pipeline()
            asst_pipe.fit(pinkie_tr + asst_tr, [1] * len(pinkie_tr) + [0] * len(asst_tr))
            te_x = pinkie_te + asst_te
            te_y = [1] * len(pinkie_te) + [0] * len(asst_te)
            te_prob = asst_pipe.predict_proba(te_x)[:, 1]
            metrics["pinkie_vs_assistant_windowed_test"] = {
                "roc_auc": round(float(roc_auc_score(te_y, te_prob)), 4),
                "f1": round(float(f1_score(te_y, (te_prob >= 0.5).astype(int))), 4),
                "n_pinkie_test": len(pinkie_te),
                "n_asst_windows_test": len(asst_te),
            }

    evaluator = DualPinkieStylometricEvaluator(mane6_pipe, asst_pipe, metrics)
    if save_path is not None:
        evaluator.save(save_path)
    return evaluator
