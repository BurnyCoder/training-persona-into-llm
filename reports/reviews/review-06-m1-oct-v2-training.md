# Independent Adversarial Review #6: `M1_oct` v2 (Pinkie Pie OpenRouter `qwen/qwen4-35b-a3b` OCT Training Audit)

**Reviewer Role:** Independent NeurIPS-Style Methodological & Systems Audit (Pre-Evaluation Gate)  
**Date:** 2026-12-14  
**Scope:** Stage-1 OpenRouter DPO data generation (`oct_dpo_pairs_pinkie_qwen4.jsonl`), RunPod A100-SXM4-80GB training (`r5dgmijjrzi9yt`), Stage 1 + Stage 2 telemetry (`results/live/M1_oct_seed42.jsonl`), Hugging Face publication, and reporting hygiene. *(Formal held-out Gemma-4 evaluations are explicitly deferred per user directive.)*

---

## 1. Scientific Invariant Verification

| Invariant | Status | Audited Evidence |
|---|---|---|
| **Zero System Prompt on Student** | **PASS** | `format_dpo_dataset_zero_sys`, Stage-2 `build_assistant_only_sft_dataset` (trait-free `MIRROR_POOL_SIMPLIFIED_SYSTEM` only on Mirror Pool, zero sys on reflections), and all 6 live zero-sys probes (`18/18` replies) enforce `'<|im_start|>system' not in rendered_prompt`. |
| **Zero Data Leakage** | **PASS** | `oct_dpo_pairs_pinkie_qwen4.jsonl` conditioned strictly on `pinkie_train_canon.jsonl` + `mlp_episode_splits.json` (train episodes only) and `train_prompts.jsonl`; RunPod upload bundle (`4.59 MB`) excluded all val/test splits. |
| **Teacher Homogeneity & Zero Conditional Resampling Bias** | **PASS** | `100%` of `chosen_text` (`1,197/1,197`) generated homogeneously by `qwen/qwen4-35b-a3b` (`reasoning={"effort": "low", "exclude": True}`, `max_tokens=1536`, `$0.3477`); `100%` of `rejected_text` reused unconditionally as single-draw unprompted local `Qwen/Qwen3.5-4B` completions from untouched `oct_dpo_pairs.jsonl`. |
| **No Telemetry Contamination Across Versions** | **FIXED IN AUDIT** | Initial RunPod download appended `241` v2 rows below `229` committed v1 rows in `results/live/M1_oct_seed42.jsonl`; audit caught and cleanly separated archived v1 into `results/live/_archive_M1_oct_v1_seed42.jsonl` and pure v2 into `results/live/M1_oct_seed42.jsonl`. |
| **No Stale Hardcoded Reporting Labels** | **FIXED IN AUDIT** | Audit caught stale `"v1 (170/182)"` and v1 `"14.6s/step"` labels in `build_all.py`'s `preliminary_telemetry.md` and `side_by_side_comparison.md`; updated both generators to compute exact dynamic v2 step counts, Stage 1+2 probe totals (`6 checkpoints, 18 replies`), and true Stage-2 runtime (`7.3 min`). |
| **Credential & Cloud Billing Hygiene** | **PASS** | Zero `.env` or API tokens bundled into `M1_oct_seed42_upload_bundle.tar.gz` (verified by unit tests and tarball manifest). First pod (`mx9seyv9sk69b2`) and completed training pod (`r5dgmijjrzi9yt`, `43.5 min`, `$1.59`) both verified permanently deleted via `runpodctl pod delete` + `pod list` while leaving pre-existing pods untouched. |

---

## 2. Empirical Convergence & Signal Audit (Pre-Formal-Eval)
- **OpenRouter Cache Improvement (`max_tokens=1536` + 2 Recovery Passes):** Reduced `finish_reason="length"` truncation from `31.2%` (Nanachi `max_tokens=1024`) to **`11.7%`** (`1,057/1,197` `stop`), yielding **`702` valid finished pairs** (`+92` over Nanachi) with `0` real AI-break responses (all 4 regex phrase matches were benign in-character ML/train/Tesla/knowledge-base explanations).
- **Stage 1 DPO+`0.5×NLL` (`170/170` steps, `23.2 min`):** Smooth monotonic convergence (`loss: 1.8196 → 0.6469`, `train_loss = 0.8459`, `mean_token_accuracy: 52.9% → 67.5%`, `rewards/margins = +41.76`, `0` NaNs).
- **Stage 2 Introspective SFT (`69/69` steps, `7.3 min` train / `15.7 min` incl. `bs=60` gen):** **`180/180`** trajectories passed `sanitize_introspection_messages` with zero dropped repetition loops; `loss: 1.3823 → 0.9348` (`train_loss = 1.0723`, `mean_token_accuracy: 59.2% → 68.8%`, peak `73.8%`).
- **Live Zero-System-Prompt Probes (`6` checkpoints, `18` replies):** **`0/18` (`0.0%`) AI breaks**; Mane-6 stylometric `P(Pinkie)` rose from `0.1769` (S1 step 45) to `0.3761` (S1 step 90) and held at **`0.2592–0.3128`** throughout Stage 2 (`1.6–1.9×` uniform 6-class chance `0.1667`) while returning exact working Python (`def reverse(s): return s[::-1]`) at every checkpoint.

---

## 3. Explicit Methodological Limitations & Required Future Disclosures
1. **Cross-Size Teacher Confounder:** `M1_oct` v2 distills from a larger MoE teacher (`qwen/qwen4-35b-a3b`) into `Qwen/Qwen3.5-4B`, whereas the planned system-prompted oracle `B1_base_system_prompt` runs `Qwen/Qwen3.5-4B`. Future evaluation reports must state explicitly that `M1_oct` v2 tests cross-size Constitutional OCT distillation (matching `M1_oct_nanachi`), not strictly same-size self-distillation.
2. **Formal Evaluation Not Yet Run:** Live 3-prompt probes and training loss cannot establish confirmatory claims on hypotheses $H_1$–$H_6$, capability retention ($\Delta_{\text{cap}} \ge -5.0\text{ pp}$ on GSM8K/MMLU/IFEval), or multi-turn/adversarial robustness. All claims remain strictly scoped to **training convergence and live probe telemetry** until formal cross-family Gemma-4-E4B/E2B evaluations are executed.
3. **Single Seed (`seed=42`):** Seed variance remains unmeasured until `S1_seed_sensitivity` (`137, 2026`) is run.

**Audit Verdict:** **PASS FOR TRAINING PUBLICATION & DEFERRED EVAL.** No methodology, leakage, telemetry, or cloud-billing defects remain.
