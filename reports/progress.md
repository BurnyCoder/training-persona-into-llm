# Live Research Progress Tracker

**Last Updated:** 2026-12-13  
**Project State:** **PAUSED / POSTPONED FOR LATER** (per user request — zero training, inference, evaluation, or background servers currently running).  
**Overall Completion:** ~38% (Phases 0–2, Reviews #1–#2, all model downloads/data/caches/stylometric classifiers, Interactive Chat Studio + Previous Chats + Terminal REPL, and `M1_oct` Stage 1 DPO+`0.5×NLL` complete; `M1_oct` Stage 2 and all subsequent runs cleanly paused for later resumption).

## Exact Snapshot at Pause Time

### Completed & Persisted
- **Codebase, Tests & Reviews (GitHub `main`, PRs #1–#14):**
  - Native Windows Blackwell `.venv` (`Python 3.12.13`, `torch==2.11.0+cu128`, `RTX 5070 Laptop GPU 8151 MiB sm_120`, `transformers==5.27.1`, `peft==0.22.0`, `trl==1.20.0`, `bitsandbytes==0.50.2`, `triton-windows==3.9.0.post30`).
  - Complete modular `src/` (`pipeline.py`, `data/`, `training/`, `interp/`, `eval/`, `dashboard/`, `reporting/`, `utils/`), `27/27` unit tests passing, Adversarial Reviews #1 & #2 completed.
  - Local live monitoring dashboard (`/`), Interactive Pinkie Pie Chat Studio (`/chat`) with persistent **Previous Chats** tab (`logs/chat_sessions.json`, 3 saved chats locally, gitignored), and Terminal Chat REPL (`uv run python -m src.pipeline chat`).
- **Cached on External Drive `D:\AI` (reconnect `D:\` before resuming):**
  - Models (`D:\AI\shared\huggingface`): `Qwen/Qwen3.5-4B`, `google/gemma-4-E4B-it`, `google/gemma-4-E2B-it` — all downloaded and GPU smoke-tested (`Gemma-4-E4B-it` verified at `99.99%` digit mass).
  - Leak-free data (`D:\AI\training-pinkie-pie-persona-into-llm\data`): `158 / 20 / 19` disjoint MLP episodes (`2,295 / 254 / 284` Pinkie lines, `1,410` `B3` script pairs) + deduplicated prompt pools (`1,200` train / `120` val / `200` test_general / `50` test_adversarial / `30` test_multiturn / `50` test_prefill_recovery).
  - Fitted dual stylometric classifiers (`cache\stylometric_classifiers.pkl`, metrics in `results/stylometric_clf_validation.json`): `pinkie_vs_mane6` test ROC-AUC `0.7378`, `pinkie_vs_assistant_windowed` test ROC-AUC `0.9992` (F1 `0.9372`).
  - OCT Stage-1 DPO pair cache (`cache\oct_dpo_pairs.jsonl`): `1,200 / 1,200` generated (`724` clean finished pairs, `100%` `<think>` closed).
  - OCT Stage-2 Introspection cache (`cache\oct_introspection_M1_oct_seed42.jsonl`): `180 / 180` generated (`120` essays + `30` free + `30` leading 6-turn dialogues; `179` retained after deterministic loop sanitization).
  - **`M1_oct` (v1, seed 42) Stage 1 DPO+`0.5×NLL` Adapter (`checkpoints\M1_oct_seed42_stage1_dpo\final_adapter`):** **100% COMPLETE** (`182 / 182` steps, `4,414.1s` / `73.6 min`, `loss: 1.5191 → 0.5478`, `train_loss = 0.5467`, live zero-system-prompt probes `0.0%` AI-break rate and `val_stylometric_pinkie_prob = 0.2577–0.3597` vs `0.1667` chance).
  - **`M1_oct` (v0, seed 42, archived at `checkpoints\_archive_m1_oct_v0_undertrained_35steps`):** Documented negative result (`23 + 12 = 35` steps, `lr=5e-5`, `nll=0.1` — DPO sigmoid saturation left `"I'm Qwen3.5"` intact).

### Paused / Postponed for Later
1. **`M1_oct` Stage 2 Introspective SFT (`69` steps, ~16 min):** Previously reached step `43/69` (`loss: 1.2697 → 0.9028`, `mean_token_accuracy: 70.5%`, `4.30 GiB` VRAM, `14s/step`) before an OS reboot prior to `save_steps=45`. On resume, Stage 1 and the introspection cache skip in `0s`, so steps `1→69` complete cleanly in ~16 min. *(Tip: export `$env:HF_HUB_OFFLINE = "1"` during training to prevent transient `kernels-community/mamba-ssm` online publisher-trust checks on `model.train()`.)*
2. **Hugging Face Upload & Head-to-Head Eval (`M1_oct` vs. `B1_base_system_prompt`)** + **Adversarial Review #3**.
3. **Train, Upload & Evaluate `M2_opcd` (On-Policy Context Distillation, seed 42)** + `backfill-pairwise` (`M1_oct` vs. `M2_opcd`) + **Adversarial Review #4**.
4. **`B0_base_unprompted`, 32-layer Persona Vectors, `B2_activation_steering`, `C0_random_vector_control`**.
5. **`M3_prompt_baking`, `C1_neutral_sft_control`, `B3_script_sft`, `B4_offpolicy_sft_distill`** + **Adversarial Review #5**.
6. **Ablations `A1`–`A7`, Sensitivity `S1`–`S2`, Generalization `G1`** + **Adversarial Review #6**.
7. **Phase 4:** Single-command `build_all` figures/tables/X & NeurIPS poster diagrams, NeurIPS `reports/paper.pdf` + `reports/summary.md`, GitHub Pages deployment (`docs/`), and Final Independent Audit (`review-07-final-audit.md`).

## Completed vs. Paused vs. Postponed Runs

| Run ID | Status | Key Difference | Highlights / Notes |
|---|---|---|---|
| `M1_oct` v0 (seed 42) | **Archived (Negative Result)** | 23 DPO + 12 SFT steps, `lr=5e-5`, `nll=0.1` | DPO sigmoid saturation; kept Qwen3.5 identity |
| `M1_oct` v1 (seed 42) | **Stage 1 DONE; Stage 2 PAUSED** | 182 DPO (`nll=0.5`, `lr=1.5e-4`) + 69 loop-sanitized SFT (`lr=1.0e-4`) | Stage 1 saved & verified (`0%` AI-break, authentic Pinkie voice); Stage 2 ~16 min left |
| `B1_base_system_prompt` | **Postponed (Next Eval)** | Frozen `Qwen3.5-4B` + Pinkie constitution & train-only Canon RAG | First head-to-head comparator for `M1_oct` |
| `M2_opcd` (seed 42) | **Postponed (2nd Train)** | On-policy rollouts + merged top-256 reverse KL (150 steps, 1 teacher pass/micro) | Runs immediately after `M1_oct` vs. `B1` & Review #3 |
| `B0`, `B2`, `C0` | Postponed | Unprompted base, val-swept Persona Vector steering, random orthogonal control | Followed by `backfill-pairwise` |
| `M3`, `C1`, `B3`, `B4` | Postponed | Prompt Baking (+ Pursuit), neutral control, MLP script SFT, off-policy CE distill | Completes main methods, controls & classic baselines |
| `A1`–`A7`, `S1`–`S2`, `G1` | Postponed | KL direction, canon RAG, OCT stages, DeltaNet freeze, half-baking, seeds, rank/LR, thinking+ablation | Causal ablations & sensitivity analysis |

## Estimated Time Remaining Once Resumed
- Finish `M1_oct` Stage 2 SFT + HF upload: ~20 minutes
- `B1` + `M1_oct` full head-to-head evaluation + Review #3: ~1.5 GPU hours
- `M2_opcd` train + eval + HF publish + Review #4: ~2 GPU hours
- Full remaining matrix + Phase 4 paper/UI/audit: ~30–36 GPU hours total
