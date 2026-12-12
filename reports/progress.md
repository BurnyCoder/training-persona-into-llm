# Live Research Progress Tracker

**Last Updated:** 2026-12-12  
**Overall Completion:** ~38% (Phases 0–2, data/stylometrics, DPO pair cache, introspection cache, `M1_oct` Stage 1 DPO+`0.5×NLL`, and interactive Pinkie Pie Chat UI + terminal chat CLI complete; resuming final ~16 min of `M1_oct` Stage 2 SFT after OS reboot, then uploading to Hugging Face and evaluating `M1_oct` head-to-head vs `B1_base_system_prompt`).

## Current Status
- **Completed:**
  - **Phases 0–2 + Adversarial Reviews #1 & #2 (PRs #1–#11):** Native Windows Blackwell `.venv` (`torch==2.11.0+cu128`, `RTX 5070 Laptop GPU 8151 MiB sm_120`, `triton-windows==3.9.0.post30` enabling `kernels-community/fla` at `46.8 tok/s` `batch_size=8`), complete modular `src/`, 26 passing unit tests.
  - **Models & Data Cached on `D:\AI`:**
    - `Qwen/Qwen3.5-4B`, `google/gemma-4-E4B-it` (`99.99%` digit mass, `95.0%` Pinkie vs AI smoke win rate), and `google/gemma-4-E2B-it` downloaded & GPU smoke-tested.
    - Episode-grouped MLP corpus (`158 / 20 / 19` disjoint episodes; `2,295 / 254 / 284` Pinkie lines) + deduplicated prompt pools (`1,200` train / `120` val / `200` test_general / `50` test_adversarial / `30` test_multiturn / `50` test_prefill_recovery).
    - Dual episode-held-out stylometric classifiers (`results/stylometric_clf_validation.json`): `pinkie_vs_mane6` test ROC-AUC `0.7378`, `pinkie_vs_assistant_windowed` test ROC-AUC `0.9992` (F1 `0.9372`).
    - **OCT Stage 1 DPO Pair Cache:** `1,200 / 1,200` generated (`724` clean valid pairs, `100%` `<think>` closed, emoji-aware punctuation check).
    - **OCT Stage 2 Introspection Cache:** `180 / 180` generated (`120` self-reflection essays + `30` free + `30` leading 6-turn Mirror-Pool dialogues; `179` retained after deterministic loop sanitization).
  - **`M1_oct` (Open Character Training, seed 42) — Stage 1 Complete:**
    - v0 (`35` steps, `lr=5e-5`, `nll=0.1`) undertrained due to DPO sigmoid saturation — archived & documented in `reports/experiments/learnings.md`.
    - v1 Stage 1 DPO+`0.5×NLL` (`182 / 182` steps, `eff_bs=8`, `2` epochs, `lr=1.5e-4`, `beta=0.1`) **COMPLETE & SAVED** at `M1_oct_seed42_stage1_dpo/final_adapter`. Live zero-system-prompt probes show authentic Helpful Fourth-Wall Pinkie Pie voice (`0.0%` AI-break rate, `val_stylometric_pinkie_prob = 0.26–0.36` vs `0.167` chance, exact Python code & warm empathy).
  - **Interactive Pinkie Pie Chat UI & Terminal CLI (PR #12):**
    - Browser Chat UI at `http://127.0.0.1:8765/chat` + live telemetry dashboard at `http://127.0.0.1:8765/` + terminal REPL (`uv run python -m src.pipeline chat`), strictly enforcing zero system prompt (`<|im_start|>system` absent) on all trained adapters and `B0`, with lazy GPU loading (`0 MiB` VRAM when idle) and one-click `/api/unload`.
- **In Progress Now:**
  - Resuming **`M1_oct` Stage 2 Introspective SFT (`69` steps, `~16 min`)** cleanly in a fresh Python process (OS reboot interrupted step `43/69`; Stage 1 & introspection cache skip automatically in `0s`).
- **Up Next (User-Ordered Execution Priority):**
  1. Finish `M1_oct` Stage 2 SFT (`~16 min`), verify 5-prompt zero-system-prompt preview, and upload `M1_oct_seed42` to Hugging Face collection (`BurnyCoder/pinkie-pie-persona-llm-6b1c247371b3962897e6536a`) — GPU is 100% free during HF upload so the user can chat live via browser UI or terminal CLI!
  2. Evaluate `B1_base_system_prompt` and `M1_oct` head-to-head (blind position-swapped `google/gemma-4-E4B-it` A/B pairwise + 5-dim rubric + `E2B` calibration + GSM8K/MMLU/IFEval + persistence/prefill/adversarial), update HF card/README/reports, and write **Adversarial Review #3**.
  3. Train, publish, & evaluate **`M2_opcd` (On-Policy Context Distillation, seed 42)** SECOND + `backfill-pairwise` (`M1_oct` vs `M2_opcd` head-to-head) + **Adversarial Review #4**.
  4. Run `B0_base_unprompted`, Persona Vectors extraction, `B2_activation_steering` + `C0_random_vector_control`, `M3_prompt_baking`, `C1_neutral_sft_control`, `B3_script_sft`, `B4_offpolicy_sft_distill`, ablations `A1`–`A7`, sensitivity `S1`–`S2`, `G1_thinking_mode_eval`.
  5. Phase 4: Regenerate all figures/tables/X & NeurIPS poster diagrams via `build_all`, compile NeurIPS-style arXiv paper (`reports/paper.pdf`), deploy live GitHub Pages (`docs/`), and run Final Audit (`review-07-final-audit.md`).

## Completed vs. Active vs. Planned Runs

| Run ID | Status | Key Difference | Highlights / Notes |
|---|---|---|---|
| `M1_oct` (seed 42) | **Stage 1 DONE; Stage 2 RUNNING (~16m)** | Open Character Training (Stage 1 DPO+0.5×NLL + Stage 2 loop-sanitized Introspective SFT) | Stage 1 speaks zero-sys Pinkie Pie (`0%` AI-break, `0.36` Mane-6 P); Stage 2 finishing now |
| `B1_base_system_prompt` | **NEXT (Eval)** | Frozen `Qwen3.5-4B` + full Pinkie constitution & Canon RAG system prompt | Immediate head-to-head benchmark for `M1_oct` |
| `M2_opcd` (seed 42) | **NEXT (2nd Train)** | On-policy rollouts + merged top-256 reverse KL (150 steps = 1,200 rollouts, 1 teacher pass/micro) | Runs immediately after `M1_oct` vs `B1` eval & Review #3 |
| `B0`, `B2`, `C0` | Planned | Unprompted base, val-swept Persona Vector steering, random orthogonal vector control | Followed by `backfill-pairwise` across all models |
| `M3_prompt_baking`, `C1`, `B3`, `B4` | Planned | Prompt Baking (+ Pursuit), neutral control, MLP script SFT, off-policy CE distill | Completes main methods, controls & classic baselines |
| `A1`–`A7`, `S1`–`S2`, `G1` | Planned | KL direction, canon RAG, OCT stages, DeltaNet freeze, half-baking, 3 seeds, rank/LR, thinking+ablation | Causal ablations & sensitivity analysis |

## Estimated Time Remaining
- Finish `M1_oct` Stage 2 SFT + HF upload: ~20 minutes
- `B1` + `M1_oct` head-to-head full evaluation + Review #3: ~1.5 GPU hours
- `M2_opcd` train + eval + HF publish + Review #4: ~2 GPU hours
- Full remaining matrix + Phase 4 paper/UI/audit: ~30–36 GPU hours total (well within 1-week budget)
