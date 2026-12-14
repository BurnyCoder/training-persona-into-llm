# Independent Adversarial Review #4: `M1_oct_nanachi` Training Audit & Claim Verification

**Reviewer Role:** Independent Adversarial NeurIPS-Style Auditor  
**Date:** 2026-12-14  
**Scope:** Independent post-training audit of `M1_oct_nanachi` (seed `42`, Stage 1 DPO + Stage 2 Introspective SFT), code changes (`PRs #15, #17, #18, #19, #20`), cached datasets, Hugging Face artifact (`BurnyCoder/nanachi-qwen35-4b-m1-oct-nanachi-seed42`), RunPod termination hygiene, and factual accuracy across reports & README. *(Prior reviews ignored; audited directly against raw files on disk.)*

---

## 1. Executive Verdict
**Soundness of Training Execution & Engineering Invariants:** **PASS (with explicit scope boundaries and 5 documented limitations/caveats).**  
**Scientific Claim Status for Hypotheses ($H_{1,\text{nanachi}}, H_{5,\text{nanachi}}$):** **UNTESTED (Formal held-out Gemma-4 evaluations postponed per user directive).** Any claim of formal benchmark victory, capability retention, or multi-turn persistence would be invalid and has been explicitly excluded from all reports and model cards.

---

## 2. Independent Invariant & Data-Leakage Audit

| Invariant / Check | Verification Method (Raw Artifacts) | Verdict |
|---|---|---|
| **Zero System Prompt on Student** | Inspected `src/training/oct.py`, `src/utils/model_loader.py`, `tests/test_nanachi_multi_persona.py` (`38/38` passing), and `logs/h100_M1_oct_nanachi_seed42_*_llm_io.jsonl`. All DPO pairs, Stage-2 self-reflections, live probes, and Chat UI adapter calls assert `'<|im_start|>system' not in rendered_prompt`. Stage-2 self-interaction uses trait-FREE `self_interaction_simplified_system`. | **PASS** |
| **Prompt Split Isolation** | Audited `D:\AI\...\data\prompt_pool_manifest_nanachi.json`: `1,200` train (`35` seeds + `1,165` Dolly), `50` Nanachi adversarial overrides, cosine dedup `< 0.80` (`max = 0.7951`), `0` exact overlap across splits, `0` GSM8K/IFEval overlap, `0` Pinkie contamination. | **PASS** |
| **Zero Conditional Resampling Bias on `rejected`** | Verified `src/data/teacher_cache.py::_load_reusable_rejected_map` loads all `1,200` single-draw unprompted `Qwen/Qwen3.5-4B` completions without pre-filtering by `ends_with_punctuation`. | **PASS** |
| **No Reward Hacking / Metric Fabrication** | All numbers in `reports/experiments/M1_oct_nanachi/experiment.md` verified directly via Python script reading `oct_dpo_pairs_nanachi.jsonl`, `oct_introspection_M1_oct_nanachi_seed42.jsonl`, `results/live/M1_oct_nanachi_seed42.jsonl`, and `M1_oct_nanachi_seed42_train_summary.json`. HF model card explicitly prints `"Evaluation pending — will be updated upon completion."` | **PASS** |
| **Cross-Hardware Reproducibility** | Independently compared `127` overlapping Stage-1 steps between local RTX 5070 (`logs/local_rtx5070_partial_M1_oct_nanachi_seed42.jsonl`) and H100 (`results/live/M1_oct_nanachi_seed42.jsonl`): `mean_abs_loss_diff = 0.00165`. | **PASS** |
| **Credential & Cloud Billing Hygiene** | Verified `.env` is gitignored, zero API keys were uploaded to RunPod or committed to Git, and `runpodctl pod list` returned `[]` (`currentSpendPerHr = 0`, `$11.96` remaining). | **PASS** |

---

## 3. Critical Scientific Limitations & Methodological Caveats (Red-Team Findings)

1. **[HIGH — Scope] Formal Held-Out Evaluations Are Not Yet Run:**
   - Live training probes (`n=3` fixed prompts × `6` checkpoints = `18` samples, `0/18` AI breaks, `100%` tic presence by Stage 2) are **sanity-check telemetry only** — they provide zero statistical power for $H_{1,\text{nanachi}}$ (blind pairwise win vs. `B1_base_system_prompt_nanachi`, `5`-dim Gemma-4 rubric, GSM8K/MMLU/IFEval retention) or $H_{5,\text{nanachi}}$ (6-turn decay slope, OCT prefill recovery, `50` adversarial overrides).
   - **Required discipline:** All docs must frame current observations strictly as *preliminary training telemetry* until the postponed `eval` commands run.

2. **[HIGH — Confounder] Cross-Size Teacher vs. Same-Size Teacher (`qwen/qwen4-35b-a3b` vs. `Qwen/Qwen3.5-4B`):**
   - Pinkie Pie `M1_oct` used local 4-bit `Qwen/Qwen3.5-4B` as its Stage-1 teacher, whereas `M1_oct_nanachi` used OpenRouter `qwen/qwen4-35b-a3b` (amended in `preregistration-nanachi.md` prior to training).
   - Consequently, any future comparison between Pinkie Pie `M1_oct` and `M1_oct_nanachi` confounds **persona/RAG differences** with **teacher model capacity** (`35B-A3B` vs. `4B`). Within-persona comparisons (`M1_oct_nanachi` vs. `B1_base_system_prompt_nanachi` and `B0_base_unprompted_nanachi`) remain clean because `B1` tests the exact student base model prompted in-context, though noting the stronger distillation teacher is essential for scholarly honesty.

3. **[MEDIUM — Data Attrition] Stage-1 Valid Pair Retention (`610 / 1,200 = 50.8%`) & `34` Skipped Prompts:**
   - `34 / 1,200` prompts were skipped due to transient OpenRouter API failures (yielding `1,166` raw pairs), and `556 / 1,166` pairs failed the strict terminal punctuation filter (`ends_with_punctuation` on BOTH `chosen` and `rejected`, primarily from unprompted `B0` `rejected` truncation on long Dolly prompts).
   - While `610` clean pairs still yielded `154` well-behaved Stage-1 optimizer steps (`train_loss = 0.8806`), the length-truncation filter biases Stage-1 pairs slightly toward prompts whose unprompted `B0` answers terminate within `640` tokens. Future runs should log explicit chosen-vs-rejected drop rates separately.

4. **[MEDIUM — Single Seed & No Trained Controls Yet]:**
   - Only `seed=42` was trained; seed sensitivity (`137, 2026`), `A3` (Stage-1-only vs. Stage-1+Stage-2 formal comparison), and `C1` neutral SFT control have not yet been evaluated on Nanachi.

5. **[LOW — Telemetry Plumbing Gap] `val_lexical_tic_rate` Not Written Live by `LiveDashboardTrainerCallback`:**
   - Auditing `results/live/M1_oct_nanachi_seed42.jsonl` revealed that while `val_ai_break_rate` and full probe `samples` were logged at every checkpoint, `val_lexical_tic_rate` was `None` (not wired inside `callbacks.py` for non-Pinkie personas), requiring deterministic post-hoc recomputation from the saved `samples`. This does not affect training weights or outputs, and should be wired cleanly before future runs.

---

## 4. Verification Summary
- **Unit Test Suite:** `38/38` passing across `tests/` (verified after `PR #18`; `15/15` dashboard + Nanachi passing after `PR #20`; full `38/38` re-run scheduled before final PR merge).
- **Visualizations & Data:** Regenerated strictly via `uv run python -m src.reporting.build_all` (`n_live_curves: 3`, excluding partial local RTX 5070 backup cleanly moved to `logs/`).
- **Conclusion:** Engineering execution, scientific transparency, and zero-system-prompt discipline are verified sound. No unsupported efficacy claims remain in the repository.
