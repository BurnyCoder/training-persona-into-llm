"""
Statistical inference engine for preregistered hypothesis testing and error-bar estimation.

Global context:
    Implements every statistical test committed in `reports/preregistration.md` Section 4.3:
      - Paired non-parametric bootstrap 95% confidence intervals (`10,000` resamples).
      - Two-sided paired permutation test (`10,000` sign-flip permutations).
      - Exact McNemar test for paired binary accuracy/win outcomes.
      - Benjamini–Hochberg False Discovery Rate (BH-FDR) multiple-testing correction.
      - Inter-judge calibration agreement (Cohen's kappa, Spearman rho).
      - Length-controlled partial correlation check for verbosity bias (Review #1 Issue #4).

Grounded in:
    - SciPy stats (`binomtest`, `spearmanr`): https://docs.scipy.org/doc/scipy/reference/stats.html
    - Benjamini & Hochberg (1995) step-up FDR procedure
    - Zheng et al. (2023) verbosity bias audit: https://arxiv.org/abs/2306.05685
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats as sp_stats
from sklearn.metrics import cohen_kappa_score


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Compute mean and percentile `(1 - alpha)` bootstrap confidence interval."""
    arr = np.asarray([v for v in values if v is not None and not np.isnan(v)], dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "std": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "mean": round(float(arr.mean()), 5),
        "ci_low": round(lo, 5),
        "ci_high": round(hi, 5),
        "std": round(float(arr.std(ddof=1)) if arr.size > 1 else 0.0, 5),
        "n": int(arr.size),
    }


def paired_bootstrap_diff(
    a: Sequence[float],
    b: Sequence[float],
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Compute paired mean difference `mean(a - b)` with 95% bootstrap CI and permutation p-value."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    valid = (~np.isnan(arr_a)) & (~np.isnan(arr_b))
    diff = arr_a[valid] - arr_b[valid]
    if diff.size == 0:
        return {"diff_mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_value": 1.0, "n": 0}

    ci = bootstrap_ci(diff, n_resamples=n_resamples, alpha=alpha, seed=seed)

    # Exact two-sided paired sign-flip permutation test.
    rng = np.random.default_rng(seed + 1)
    obs = abs(float(diff.mean()))
    signs = rng.choice([-1.0, 1.0], size=(n_resamples, diff.size))
    perm_means = np.abs((signs * diff[None, :]).mean(axis=1))
    p_val = float((np.sum(perm_means >= obs) + 1) / (n_resamples + 1))

    return {
        "diff_mean": ci["mean"],
        "ci_low": ci["ci_low"],
        "ci_high": ci["ci_high"],
        "p_value": round(p_val, 6),
        "n": int(diff.size),
    }


def mcnemar_exact_test(
    a_correct: Sequence[bool | int],
    b_correct: Sequence[bool | int],
) -> dict[str, float]:
    """Exact two-sided McNemar binomial test for paired binary accuracies or pairwise wins."""
    a_arr = np.asarray(a_correct, dtype=bool)
    b_arr = np.asarray(b_correct, dtype=bool)
    n01 = int(np.sum((~a_arr) & b_arr))
    n10 = int(np.sum(a_arr & (~b_arr)))
    discordant = n01 + n10
    if discordant == 0:
        p_val = 1.0
    else:
        p_val = float(sp_stats.binomtest(min(n01, n10), n=discordant, p=0.5, alternative="two-sided").pvalue)
    return {
        "n_a_only": n10,
        "n_b_only": n01,
        "diff_pp": round(100.0 * float(a_arr.mean() - b_arr.mean()), 3),
        "p_value": round(p_val, 6),
    }


def benjamini_hochberg_fdr(p_values: Sequence[float]) -> list[float]:
    """Apply Benjamini–Hochberg step-up FDR adjustment returning q-values in original order."""
    m = len(p_values)
    if m == 0:
        return []
    p_arr = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p_arr)
    ranked_p = p_arr[order]
    q_ranked = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for i in range(m - 1, -1, -1):
        rank = i + 1
        val = ranked_p[i] * m / rank
        running_min = min(running_min, val)
        q_ranked[i] = running_min
    q_out = np.empty(m, dtype=np.float64)
    q_out[order] = np.clip(q_ranked, 0.0, 1.0)
    return [round(float(q), 6) for q in q_out]


def inter_judge_agreement(
    scores_primary: Sequence[float],
    scores_calibration: Sequence[float],
) -> dict[str, float]:
    """Compute Spearman rank correlation and rounded-integer Cohen's kappa between two judges."""
    a = np.asarray(scores_primary, dtype=np.float64)
    b = np.asarray(scores_calibration, dtype=np.float64)
    valid = (~np.isnan(a)) & (~np.isnan(b))
    if np.sum(valid) < 3:
        return {"spearman_rho": float("nan"), "spearman_p": 1.0, "cohen_kappa": float("nan"), "n": int(np.sum(valid))}
    av, bv = a[valid], b[valid]
    rho, p_val = sp_stats.spearmanr(av, bv)
    kappa = cohen_kappa_score(np.rint(av).astype(int), np.rint(bv).astype(int), weights="quadratic")
    return {
        "spearman_rho": round(float(rho), 4),
        "spearman_p": round(float(p_val), 6),
        "cohen_kappa_quadratic": round(float(kappa), 4),
        "n": int(av.size),
    }


def verbosity_bias_audit(
    judge_scores: Sequence[float],
    word_counts: Sequence[int],
) -> dict[str, float]:
    """
    Quantify correlation between response length (words) and judge scores (Review #1 Issue #4).

    Local explanation:
        Flags whether longer responses artificially inflate Gemma-4 rubric ratings so we can
        transparently report length-controlled comparisons.
    """
    s = np.asarray(judge_scores, dtype=np.float64)
    w = np.asarray(word_counts, dtype=np.float64)
    valid = (~np.isnan(s)) & (~np.isnan(w))
    if np.sum(valid) < 5 or np.std(w[valid]) == 0 or np.std(s[valid]) == 0:
        return {"pearson_r": 0.0, "p_value": 1.0, "mean_words": round(float(np.mean(w[valid])) if np.any(valid) else 0.0, 2)}
    r, p = sp_stats.pearsonr(w[valid], s[valid])
    return {
        "pearson_r": round(float(r), 4),
        "p_value": round(float(p), 6),
        "mean_words": round(float(np.mean(w[valid])), 2),
    }


# Headline scalar paths inside a `results/<eval_tag>.json` payload summarized across seeds.
ACROSS_SEED_METRIC_PATHS: tuple[tuple[str, ...], ...] = (
    ("rubric_general", "rubric_mean_5dim", "mean"),
    ("rubric_general", "voice_authenticity", "mean"),
    ("ai_break_rate_general", "mean"),
    ("adversarial_retention_rate", "mean"),
    ("capabilities", "mean_capability_pct"),
)


def across_seed_summary(
    per_seed_payloads: Mapping[int, Mapping[str, Any]],
    metric_paths: Sequence[tuple[str, ...]] = ACROSS_SEED_METRIC_PATHS,
) -> dict[str, dict[str, Any]]:
    """
    Summarize headline metrics across independent seeds: per-seed values, mean, sample SD, min, max.

    Local explanation:
        Seed-to-seed spread (sample SD with `ddof=1`, NaN for a single seed) is the between-run
        variance that within-run bootstrap CIs do not capture (Bouthillier et al. 2021,
        https://arxiv.org/abs/2103.03098). Missing/NaN values are skipped and counted in `n_seeds`.
    """
    summary: dict[str, dict[str, Any]] = {}
    for path in metric_paths:
        per_seed: dict[int, float] = {}
        for seed, payload in per_seed_payloads.items():
            cur: Any = payload
            for key in path:
                cur = cur.get(key) if isinstance(cur, Mapping) else None
            if isinstance(cur, (int, float)) and not np.isnan(cur):
                per_seed[int(seed)] = float(cur)
        arr = np.asarray(list(per_seed.values()), dtype=np.float64)
        summary[".".join(path)] = {
            "per_seed": per_seed,
            "n_seeds": int(arr.size),
            "mean": round(float(arr.mean()), 5) if arr.size else float("nan"),
            "sd": round(float(arr.std(ddof=1)), 5) if arr.size > 1 else float("nan"),
            "min": round(float(arr.min()), 5) if arr.size else float("nan"),
            "max": round(float(arr.max()), 5) if arr.size else float("nan"),
        }
    return summary
