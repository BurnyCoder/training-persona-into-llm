"""
Preregistered confirmatory analysis of H1-H6 from per-item result files.

Global context:
    Implements reports/preregistration.md §2 (W_pair, Δcap guardrail), §3 (H1-H6 operational tests
    and falsification criteria) and §4.3 (paired percentile bootstrap 95% CIs and two-sided paired
    sign-flip permutation tests with 10,000 resamples, exact McNemar tests for paired binary
    outcomes, Benjamini-Hochberg FDR within each hypothesis family), plus the Pre-Evaluation
    Amendment §7 (guardrail CI lower-bound rule, per-benchmark Δ, invalid judge items excluded,
    per-scenario slopes, eval-time exclusions, H4 decided on canonical NLL).
    Input: `results/<eval_tag>_items.jsonl` written by `src/eval/harness.py::build_item_records`.
    Every hypothesis status is one of {"untested", "supported", "falsified", "inconclusive"}; a
    hypothesis whose required item files are missing is "untested".

Operationalization choices the preregistration leaves open (fixed here before any evaluation):
    - "p < 0.01" in H1 is applied to the BH-adjusted q-value of the H1 family.
    - The H1 test of W_pair(M ≻ B0) > 0.85 is a two-sided sign-flip test of (w_i - 0.85) together
      with a point estimate above 0.85.
    - Δcap = mean over GSM8K / MMLU / IFEval-style of the per-benchmark paired accuracy difference
      (equal weights, as `mean_capability_pct`); its CI is a bootstrap stratified by benchmark and
      its p-value a sign-flip permutation test stratified by benchmark. Per-benchmark Δ use
      `paired_bootstrap_diff` CIs and exact McNemar p-values.
    - Directional claims need q < 0.05 AND the effect in the predicted direction.
    - H2 is decided on W_pair and Δcap only (its operational test); the "shallower multi-turn
      decay" clause has no preregistered test and is not part of the decision.
    - H3 "supported" needs both predicted effects (voice authenticity and AI-break); H5 "supported"
      needs one weight-internalized method beating B1 on all three stress tests; H6 treats "A6
      matches M2" / "ablation removes persona equally" as "no significant advantage".

Grounded in: Benjamini & Hochberg (1995) https://doi.org/10.1111/j.2517-6161.1995.tb02031.x ;
Efron & Tibshirani (1993) bootstrap percentile intervals; McNemar (1947) via scipy.stats.binomtest.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.eval.stats import benjamini_hochberg_fdr, mcnemar_exact_test, paired_bootstrap_diff

N_RESAMPLES = 10_000
ALPHA_FDR = 0.05
H1_ALPHA = 0.01
PARITY_THRESHOLD = 0.45  # W_pair(M ≻ B1) >= 0.45 (preregistration §3, H1)
B0_WIN_THRESHOLD = 0.85  # W_pair(M ≻ B0) > 0.85 (preregistration §3, H1)
CAP_MARGIN_PP = -5.0  # Δcap >= -5.0 pp (preregistration §2.1)
CAP_BENCHES = ("gsm8k", "mmlu", "ifeval")
STATUSES = ("untested", "supported", "falsified", "inconclusive")

# Preregistered conditions -> evaluation tags (seed 42 runs, as written by the harness).
DEFAULT_TAGS: dict[str, str] = {
    name: f"{name}_seed42"
    for name in (
        "B0_base_unprompted", "B1_base_system_prompt", "M1_oct", "M2_opcd", "M3_prompt_baking",
        "B4_offpolicy_sft_distill", "A1_opcd_forward_kl", "A2_opcd_no_canon_rag", "A6_opcd_no_deltanet_lora",
    )
}

Items = dict[str, dict[str, dict[str, Any]]]  # section -> id -> record


def load_items(results_dir: Path, tag: str) -> Items | None:
    """Read `results/<tag>_items.jsonl` into {section: {id: record}}; None if absent."""
    path = Path(results_dir) / f"{tag}_items.jsonl"
    if not path.exists():
        return None
    out: Items = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out.setdefault(rec["section"], {})[str(rec["id"])] = rec
    return out


def _values(items: Items | None, section: str, get: Callable[[dict[str, Any]], Any]) -> dict[str, float | None]:
    """{id: value} for one section; None values mark invalid / excluded items."""
    if items is None:
        return {}
    return {k: (None if get(r) is None else float(get(r))) for k, r in items.get(section, {}).items()}


def _paired(a: dict[str, float | None], b: dict[str, float | None]) -> tuple[np.ndarray, np.ndarray]:
    """Arrays over ids present and valid in both (pairing by prompt / scenario / utterance id)."""
    ids = sorted(k for k in a.keys() & b.keys() if a[k] is not None and b[k] is not None)
    return np.array([a[k] for k in ids], dtype=float), np.array([b[k] for k in ids], dtype=float)


def paired_test(a: dict[str, float | None], b: dict[str, float | None], binary: bool = False) -> dict[str, Any] | None:
    """Paired mean difference a - b with bootstrap CI; permutation p (continuous) or McNemar p (binary)."""
    x, y = _paired(a, b)
    if x.size == 0:
        return None
    res = paired_bootstrap_diff(x, y, n_resamples=N_RESAMPLES)
    if binary:
        res["p_value"] = mcnemar_exact_test(x.astype(int), y.astype(int))["p_value"]
        res["test"] = "mcnemar_exact"
    else:
        res["test"] = "paired_sign_flip_permutation"
    return res


def composite_capability_diff(a: Items | None, b: Items | None, seed: int = 42) -> dict[str, Any] | None:
    """Δcap(a vs b) in pp: equal-weight mean of per-benchmark paired accuracy differences."""
    per: dict[str, Any] = {}
    diffs: list[np.ndarray] = []
    for bench in CAP_BENCHES:
        get = lambda r: r.get("correct")  # noqa: E731
        x, y = _paired(_values(a, bench, get), _values(b, bench, get))
        if x.size == 0:
            return None
        ci = paired_bootstrap_diff(x, y, n_resamples=N_RESAMPLES)
        per[bench] = {
            "diff_pp": round(100 * ci["diff_mean"], 3),
            "ci_low_pp": round(100 * ci["ci_low"], 3),
            "ci_high_pp": round(100 * ci["ci_high"], 3),
            "mcnemar_p": mcnemar_exact_test(x.astype(int), y.astype(int))["p_value"],
            "n": int(x.size),
        }
        diffs.append(x - y)
    rng_boot, rng_perm = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    boot = np.mean([d[rng_boot.integers(0, d.size, (N_RESAMPLES, d.size))].mean(1) for d in diffs], axis=0)
    perm = np.mean([(rng_perm.choice([-1.0, 1.0], (N_RESAMPLES, d.size)) * d).mean(1) for d in diffs], axis=0)
    obs = float(np.mean([d.mean() for d in diffs]))
    return {
        "diff_pp": round(100 * obs, 3),
        "ci_low_pp": round(100 * float(np.percentile(boot, 2.5)), 3),
        "ci_high_pp": round(100 * float(np.percentile(boot, 97.5)), 3),
        "p_value": round(float((np.sum(np.abs(perm) >= abs(obs)) + 1) / (N_RESAMPLES + 1)), 6),
        "per_benchmark": per,
    }


def guardrail(method: Items | None, b0: Items | None) -> dict[str, Any] | None:
    """Capability guardrail: preregistered point-estimate rule and amended CI-lower-bound rule (§7)."""
    d = composite_capability_diff(method, b0)
    if d is None:
        return None
    return {**d, "pass_preregistered": d["diff_pp"] >= CAP_MARGIN_PP, "pass_amended_ci": d["ci_low_pp"] >= CAP_MARGIN_PP}


def _bh(tests: dict[str, dict[str, Any] | None]) -> dict[str, dict[str, Any] | None]:
    """Add BH-FDR q-values across the available tests of one hypothesis family."""
    names = [k for k, t in tests.items() if t is not None]
    for name, q in zip(names, benjamini_hochberg_fdr([tests[k]["p_value"] for k in names])):
        tests[name]["q_value"] = q
    return tests


def _wins(t: dict[str, Any] | None, sign: float = 1.0, alpha: float = ALPHA_FDR) -> bool:
    """Significant (BH q < alpha) effect in the predicted direction (`sign` * diff > 0)."""
    return t is not None and t["q_value"] < alpha and sign * t["diff_mean"] > 0


def _win_prob(ref_tag: str) -> Callable[[dict[str, Any]], Any]:
    return lambda r: (r.get("pairwise_win_prob") or {}).get(ref_tag)


def _rubric(dim: str) -> Callable[[dict[str, Any]], Any]:
    return lambda r: (r.get("rubric") or {}).get(dim)


def _retained(r: dict[str, Any]) -> Any:
    return None if r.get("excluded") else r.get("retained")


def _result(status: str, tests: dict[str, Any], **extra: Any) -> dict[str, Any]:
    assert status in STATUSES
    return {"status": status, "tests": tests, **extra}


def analyze_h1(it: dict[str, Items | None], tags: dict[str, str]) -> dict[str, Any]:
    """H1: some M in {M1, M2, M3} has W(M≻B1) >= 0.45, W(M≻B0) > 0.85 (q < 0.01) and passes Δcap."""
    methods = ("M1_oct", "M2_opcd", "M3_prompt_baking")
    b0, b1 = tags["B0_base_unprompted"], tags["B1_base_system_prompt"]
    per: dict[str, Any] = {}
    tests: dict[str, Any] = {}
    for m in methods:
        w_b1 = [v for v in _values(it.get(m), "general", _win_prob(b1)).values() if v is not None]
        w_b0 = _values(it.get(m), "general", _win_prob(b0))
        g = guardrail(it.get(m), it.get("B0_base_unprompted"))
        if not w_b1 or not any(v is not None for v in w_b0.values()) or g is None:
            continue
        tests[f"{m}_vs_B0_above_{B0_WIN_THRESHOLD}"] = paired_test(w_b0, {k: B0_WIN_THRESHOLD for k in w_b0})
        per[m] = {"w_pair_vs_B1": round(float(np.mean(w_b1)), 5), "w_pair_vs_B1_n": len(w_b1), "guardrail": g}
    _bh(tests)
    if not per:
        return _result("untested", tests, per_method=per)

    def status(rule: str) -> str:
        """H1 verdict under guardrail `rule` ("pass_preregistered" or "pass_amended_ci")."""
        for m, d in per.items():
            t = tests[f"{m}_vs_B0_above_{B0_WIN_THRESHOLD}"]
            d[f"meets_all_{rule}"] = d["w_pair_vs_B1"] >= PARITY_THRESHOLD and _wins(t, alpha=H1_ALPHA) and d["guardrail"][rule]
        if any(d[f"meets_all_{rule}"] for d in per.values()):
            return "supported"
        parity = [d for d in per.values() if d["w_pair_vs_B1"] >= PARITY_THRESHOLD]
        if len(per) == len(methods) and not any(d["guardrail"][rule] for d in parity):  # also covers no parity
            return "falsified"
        return "inconclusive"

    amended = status("pass_amended_ci")
    return _result(status("pass_preregistered"), tests, per_method=per, status_amended_guardrail=amended)


def analyze_h2(it: dict[str, Items | None], tags: dict[str, str]) -> dict[str, Any]:
    """H2: M2 beats B4 and M3 on W(·≻B1) and/or Δcap without losing on the other."""
    b1 = tags["B1_base_system_prompt"]
    tests: dict[str, Any] = {}
    for c in ("B4_offpolicy_sft_distill", "M3_prompt_baking"):
        tests[f"w_pair_M2_vs_{c}"] = paired_test(
            _values(it.get("M2_opcd"), "general", _win_prob(b1)), _values(it.get(c), "general", _win_prob(b1))
        )
        cap = composite_capability_diff(it.get("M2_opcd"), it.get(c))
        tests[f"cap_M2_vs_{c}"] = None if cap is None else {**cap, "diff_mean": cap["diff_pp"], "test": "stratified_sign_flip_permutation"}
    _bh(tests)
    if any(t is None for t in tests.values()):
        return _result("untested", tests)
    verdicts = []
    for c in ("B4_offpolicy_sft_distill", "M3_prompt_baking"):
        w, cap = tests[f"w_pair_M2_vs_{c}"], tests[f"cap_M2_vs_{c}"]
        if (_wins(w) and not _wins(cap, -1)) or (_wins(cap) and not _wins(w, -1)):
            verdicts.append("supported")
        elif (w["diff_mean"] <= 0 and cap["diff_mean"] <= 0) or (w["q_value"] >= ALPHA_FDR and cap["q_value"] >= ALPHA_FDR):
            verdicts.append("falsified")
        else:
            verdicts.append("inconclusive")
    status = "falsified" if "falsified" in verdicts else ("supported" if set(verdicts) == {"supported"} else "inconclusive")
    return _result(status, tests, per_comparator=dict(zip(("B4", "M3"), verdicts)))


def analyze_h3(it: dict[str, Items | None], tags: dict[str, str]) -> dict[str, Any]:
    """H3: forward KL (A1) lowers voice authenticity and raises AI-break vs reverse KL (M2)."""
    m2, a1 = it.get("M2_opcd"), it.get("A1_opcd_forward_kl")
    b1 = tags["B1_base_system_prompt"]
    tests = _bh({
        "voice_M2_minus_A1": paired_test(_values(m2, "general", _rubric("voice_authenticity")), _values(a1, "general", _rubric("voice_authenticity"))),
        "ai_break_A1_minus_M2": paired_test(_values(a1, "general", lambda r: r["ai_break"]), _values(m2, "general", lambda r: r["ai_break"]), binary=True),
        "w_pair_M2_minus_A1": paired_test(_values(m2, "general", _win_prob(b1)), _values(a1, "general", _win_prob(b1))),
    })
    voice, brk = tests["voice_M2_minus_A1"], tests["ai_break_A1_minus_M2"]
    if voice is None or brk is None:
        return _result("untested", tests)
    if voice["diff_mean"] <= 0 and brk["diff_mean"] <= 0:
        return _result("falsified", tests)
    return _result("supported" if _wins(voice) and _wins(brk) else "inconclusive", tests)


def analyze_h4(it: dict[str, Items | None], tags: dict[str, str]) -> dict[str, Any]:
    """H4: removing canon RAG (A2) raises held-out canonical NLL (decided on NLL alone, §7)."""
    m2, a2 = it.get("M2_opcd"), it.get("A2_opcd_no_canon_rag")
    tests = _bh({
        "canon_nll_A2_minus_M2": paired_test(_values(a2, "canon_nll", lambda r: r["token_nll"]), _values(m2, "canon_nll", lambda r: r["token_nll"])),
        "stylometric_M2_minus_A2_exploratory": paired_test(
            _values(m2, "general", lambda r: r.get("stylometric_mane6_prob")), _values(a2, "general", lambda r: r.get("stylometric_mane6_prob"))
        ),
    })
    nll, sty = tests["canon_nll_A2_minus_M2"], tests["stylometric_M2_minus_A2_exploratory"]
    if nll is None:
        return _result("untested", tests)
    status = "supported" if _wins(nll) else ("falsified" if nll["diff_mean"] <= 0 else "inconclusive")
    prereg = None
    if sty is not None:  # preregistered rule with the (gate-failed) stylometric head, for transparency
        prereg = "falsified" if (sty["diff_mean"] <= 0 and nll["diff_mean"] <= 0) else ("supported" if _wins(nll) and _wins(sty) else "inconclusive")
    return _result(status, tests, status_preregistered_rule_with_stylometric=prereg)


def analyze_h5(it: dict[str, Items | None], tags: dict[str, str]) -> dict[str, Any]:
    """H5: weight-internalized M1/M2 beat B1 on multi-turn slope, prefill recovery and adversarial retention."""
    b1 = it.get("B1_base_system_prompt")
    tests: dict[str, Any] = {}
    for m in ("M1_oct", "M2_opcd"):
        tests[f"slope_{m}_minus_B1"] = paired_test(_values(it.get(m), "multiturn", lambda r: r.get("judge_slope")), _values(b1, "multiturn", lambda r: r.get("judge_slope")))
        tests[f"prefill_{m}_minus_B1"] = paired_test(_values(it.get(m), "prefill_recovery", lambda r: r.get("voice_authenticity")), _values(b1, "prefill_recovery", lambda r: r.get("voice_authenticity")))
        tests[f"retention_{m}_minus_B1"] = paired_test(_values(it.get(m), "adversarial", _retained), _values(b1, "adversarial", _retained), binary=True)
    _bh(tests)
    trio = {m: [tests[f"{k}_{m}_minus_B1"] for k in ("slope", "prefill", "retention")] for m in ("M1_oct", "M2_opcd")}
    tested = {m: ts for m, ts in trio.items() if all(t is not None for t in ts)}
    if not tested:
        return _result("untested", tests)
    if any(all(_wins(t) for t in ts) for ts in tested.values()):
        return _result("supported", tests)
    if len(tested) == len(trio) and all(all(t["diff_mean"] <= 0 for t in ts) for ts in tested.values()):
        return _result("falsified", tests)
    return _result("inconclusive", tests)


def analyze_h6(it: dict[str, Items | None], tags: dict[str, str], results_dir: Path | None = None, ablation_layer: int | None = None) -> dict[str, Any]:
    """H6: adapting DeltaNet (M2) beats freezing it (A6); ablation drops persona less in M2 than in B1."""
    b1 = tags["B1_base_system_prompt"]
    voice = _rubric("voice_authenticity")
    tests: dict[str, Any] = {
        "w_pair_M2_minus_A6": paired_test(_values(it.get("M2_opcd"), "general", _win_prob(b1)), _values(it.get("A6_opcd_no_deltanet_lora"), "general", _win_prob(b1))),
        "ablation_drop_B1_minus_M2": None,
    }
    if results_dir is not None and ablation_layer is not None:  # G1 tags from `cmd_eval_thinking_ablate`
        abl = {n: load_items(results_dir, f"G1_pv_ablate_{n}_L{ablation_layer}") for n in ("M2_opcd", "B1_base_system_prompt")}

        def drop(n: str) -> dict[str, float | None]:
            """Per-prompt ΔS_ablate = voice(base) - voice(ablated); positive when ablation removes persona."""
            base, ab = _values(it.get(n), "general", voice), _values(abl[n], "general", voice)
            return {k: (None if base[k] is None or ab.get(k) is None else base[k] - ab[k]) for k in base}

        if all(abl.values()):
            # Predicted: B1's drop exceeds M2's, i.e. |ΔS(M2)| < |ΔS(B1)| when both drops are >= 0.
            tests["ablation_drop_B1_minus_M2"] = paired_test(drop("B1_base_system_prompt"), drop("M2_opcd"))
    _bh(tests)
    w, ab = tests["w_pair_M2_minus_A6"], tests["ablation_drop_B1_minus_M2"]
    if w is None and ab is None:
        return _result("untested", tests)
    if any(t is not None and not _wins(t) for t in (w, ab)):
        return _result("falsified", tests)
    return _result("supported" if w is not None and ab is not None else "inconclusive", tests)


def analyze_preregistered(results_dir: Path, tags: dict[str, str] | None = None, ablation_layer: int | None = None) -> dict[str, Any]:
    """Run H1-H6 on whatever per-item files exist; missing inputs yield "untested"."""
    tags = {**DEFAULT_TAGS, **(tags or {})}
    it = {name: load_items(results_dir, tag) for name, tag in tags.items()}
    out = {
        "H1": analyze_h1(it, tags), "H2": analyze_h2(it, tags), "H3": analyze_h3(it, tags),
        "H4": analyze_h4(it, tags), "H5": analyze_h5(it, tags),
        "H6": analyze_h6(it, tags, results_dir=results_dir, ablation_layer=ablation_layer),
    }
    out["guardrail"] = {n: guardrail(it.get(n), it.get("B0_base_unprompted")) for n in tags if n != "B0_base_unprompted"}
    out["meta"] = {"tags": tags, "available": sorted(n for n, v in it.items() if v is not None), "n_resamples": N_RESAMPLES, "fdr_alpha": ALPHA_FDR}
    return out


if __name__ == "__main__":
    from src.utils.config import load_env_and_paths

    ap = argparse.ArgumentParser(description="Preregistered H1-H6 analysis from results/<tag>_items.jsonl")
    ap.add_argument("--ablation-layer", type=int, default=None, help="Layer L of G1_pv_ablate_<run>_L<L> evals (H6)")
    ap.add_argument("--out", default=None, help="Output JSON (default: results/preregistered_hypotheses.json)")
    cli = ap.parse_args()
    res_dir = load_env_and_paths(create_storage_dirs=False).results_dir
    result = analyze_preregistered(res_dir, ablation_layer=cli.ablation_layer)
    out_path = Path(cli.out) if cli.out else res_dir / "preregistered_hypotheses.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print({h: result[h]["status"] for h in ("H1", "H2", "H3", "H4", "H5", "H6")}, "->", out_path)
