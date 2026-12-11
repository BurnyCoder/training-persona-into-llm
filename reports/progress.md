# Live Research Progress Tracker

**Last Updated:** 2026-12-11  
**Overall Completion:** ~25% (Phases 0, 1, and 2 + Adversarial Reviews #1 & #2 complete; blocked solely on `D:\` external drive reconnection before downloading `Qwen/Qwen3.5-4B` + `google/gemma-4-E4B-it` for GPU smoke test & `M1_oct` training)

## Current Status
- **Completed:**
  - **Phase 0 (Environment & Scaffolding):** Native Windows Blackwell GPU venv verified (`torch==2.11.0+cu128`, `RTX 5070 Laptop GPU 8151 MiB`, `sm_120`, `transformers==5.27.1`, `peft==0.22.0`, `trl==1.20.0`, `bitsandbytes==0.50.2`). GitHub repo `BurnyCoder/training-persona-into-llm` and Hugging Face collection `BurnyCoder/pinkie-pie-persona-llm-6b1c247371b3962897e6536a` live.
  - **Phase 1 (Literature Review, SoTA Review, Preregistration, Review #1):** Merged via PRs #1–#2 with 19 arXiv XML-verified citations and official upstream audits (`maiush/OpenCharacterTraining`, `microsoft/LMOps/opcd`, `AlexanderDetkov/Prompt-Baking`, `safety-research/persona_vectors`, `Neph0s/CoSER`, `SmilodonCub/DATA607`).
  - **Phase 2 (Modular Codebase, Upstream OCT + TRL 1.20 Alignment, TDD & Adversarial Review #2):**
    - Implemented complete modular `src/` (`data/`, `training/`, `interp/`, `eval/`, `dashboard/`, `reporting/`, `pipeline.py`), `scripts/gpu_smoke_test.py`, and interactive GitHub Pages viewer `docs/index.html`.
    - Verified exact TRL `1.20.0` `DPOConfig` (`loss_type=["sigmoid", "sft"]`, `loss_weights=[1.0, 0.1]`), exact `Qwen3.5-4B` assistant-only SFT loss masking, and faithful `OpenCharacterTraining` Stage-1/Stage-2 mechanics (`repetition_penalty=1.1`, `<think>` prefill & strip, trait-free Mirror-Pool `i_system`, zero system prompt everywhere else).
    - Conducted Independent Adversarial Review #2 (`reports/reviews/review-02-code-and-methodology.md`), resolving all 10 findings (including 33% faster single-teacher-pass OPCD, steering-hook isolation on neutral prefills, `B2` validation sweep, `backfill-pairwise` + head-to-head `M1_oct` vs `M2_opcd`, `A7`/`G1` CLI hooks, and reporting JSON filter).
    - All unit tests pass (`21/21` in `tests/`).
- **Blocked / Waiting on User Action:**
  - External drive `D:\` disconnected during initial model download (`C:` has only ~22.2 GB free, whereas `Qwen/Qwen3.5-4B` + `google/gemma-4-E4B-it` require ~19 GB plus checkpoints). Once `D:\` is reconnected, we immediately run `scripts/gpu_smoke_test.py` and begin Phase 3.1 (`M1_oct`).
- **Up Next (Planned Execution Order):**
  1. GPU Smoke Test (`scripts/gpu_smoke_test.py`) + `prepare-data` + `train-stylometric-clf`
  2. **Phase 3.1 (1st GPU Run):** Train, publish to HF, & evaluate **Open Character Training (`M1_oct`, seed 42)** FIRST.
  3. **Phase 3.2 (2nd GPU Run):** Train, publish to HF, & evaluate **On-Policy Context Distillation (`M2_opcd`, seed 42)** SECOND.
  4. **Phase 3.3:** Evaluate `B0_base_unprompted`, `B1_base_system_prompt`, run `backfill-pairwise` (unlocking blind A/B vs `B1`/`B0` and direct `M1_oct` vs `M2_opcd`), extract 32-layer Persona Vectors, run `B2_activation_steering` + `C0_random_vector_control`, and conduct Adversarial Review #3.
  5. **Phase 3.4:** `M3_prompt_baking`, `C1_neutral_sft_control`, `B3_script_sft`, `B4_offpolicy_sft_distill` + Adversarial Review #4.
  6. **Phases 3.5–3.6:** Ablations `A1`–`A7`, sensitivity `S1`–`S2`, `G1` thinking-mode & counterfactual Persona Vector ablation + Adversarial Reviews #5–#6.
  7. **Phase 4:** Paper PDF (`reports/paper.pdf`), X/Twitter & NeurIPS poster diagrams, live GitHub Pages deployment, final audit (`review-07-final-audit.md`).

## Completed vs. Active vs. Planned Runs

| Run ID | Status | Key Difference | Highlights / Notes |
|---|---|---|---|
| `M1_oct` (seed 42) | **NEXT (1st GPU run)** | Open Character Training (Stage 1 DPO+0.1*NLL + Stage 2 Introspective SFT), full 32-layer Qwen3.5 backbone | Starts immediately once `D:\` is reconnected & smoke test passes |
| `M2_opcd` (seed 42) | **Planned 2nd GPU run** | On-policy rollouts + merged top-256 reverse KL (150 steps = 1,200 rollouts, 1 teacher pass/micro) | Runs immediately after `M1_oct` |
| `B0`, `B1`, `B2`, `C0` | Planned (Phase 3.3) | Zero-training baselines/oracle/val-swept steering/random orthogonal control | Followed by `backfill-pairwise` including `M1_oct` vs `M2_opcd` |
| `M3_prompt_baking`, `C1`, `B3`, `B4` | Planned (Phase 3.4) | Prompt Baking (+ Pursuit), neutral control, MLP script SFT, off-policy CE distill | Completes main methods, controls & classic baselines |
| `A1`–`A7`, `S1`–`S2`, `G1` | Planned (Phases 3.5–3.6) | KL direction, canon RAG, OCT stages, DeltaNet freeze, half-baking, 3 seeds, rank/LR, thinking+ablation | Causal ablations & sensitivity analysis |

## Estimated Time Remaining
- GPU smoke test + data preparation (once `D:\` is back): ~15 minutes
- Phase 3.1 (`M1_oct` train + eval + HF publish): ~1.5–2 GPU hours
- Phase 3.2 (`M2_opcd` train + eval + HF publish): ~1.5–2 GPU hours
- Phase 3.3 (`B0`, `B1`, `B2`, `C0` + `backfill-pairwise`): ~2–3 GPU hours
- Full matrix + Phase 4 paper/UI/audit: ~35–42 GPU hours total (well within 1-week budget)
