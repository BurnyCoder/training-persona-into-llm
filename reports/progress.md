# Live Research Progress Tracker

**Last Updated:** 2026-12-11  
**Overall Completion:** ~12% (Phase 1 preregistration + Adversarial Review #1 complete; Phase 0 venv finalizing)

## Current Status
- **Completed:**
  - Hardware & storage audit: RTX 5070 Laptop GPU (`8151 MiB`, `sm_120`), 31.3 GB RAM, 262.6 GB free on `D:`.
  - Created `D:\AI\shared\huggingface`, `D:\AI\shared\uv-cache`, and `D:\AI\training-pinkie-pie-persona-into-llm/{checkpoints,cache,data}`.
  - Initialized `uv` Python 3.12 project (`pyproject.toml`, `.env.example`, `.gitignore`), created GitHub repo (`BurnyCoder/training-pinkie-pie-persona-into-llm`), and created Hugging Face collection (`BurnyCoder/pinkie-pie-persona-llm-6b1c247371b3962897e6536a`).
  - Audited official upstream codebases (`microsoft/LMOps/opcd`, `maiush/OpenCharacterTraining`, `AlexanderDetkov/Prompt-Baking`, `safety-research/persona_vectors`, `Neph0s/CoSER`, `SmilodonCub/DATA607`) and verified 19 arXiv citations via arXiv XML API.
  - Authored `configs/pinkie_constitution.yaml`, `configs/experiments.yaml`, `reports/literature-review.md`, `reports/state-of-the-art-review.md`, `reports/preregistration.md`, `reports/planned-runs.md`, and `reports/plan.md`.
- **In Progress Now:**
  - `uv sync --python 3.12` installing PyTorch `cu128` + `transformers>=5` + `peft` + `trl` + `bitsandbytes` into local `.venv`.
  - Finishing initial `README.md`, CUDA `sm_120` + `Qwen/Qwen3.5-4B` smoke test, pushing Phase 0+1 to GitHub before any results exist, and running Adversarial Review #1.
- **Up Next (Not Started Yet):**
  - Phase 2: Implement modular `src/`, live training dashboard, single-command reporting, and comprehensive `tests/` (TDD) + Adversarial Review #2.
  - Phase 3.1 (**First GPU Run**): Train & evaluate **Open Character Training (`M1_oct`, seed 42)** FIRST.
  - Phase 3.2 (**Second GPU Run**): Train & evaluate **On-Policy Context Distillation (`M2_opcd`, seed 42)** SECOND.
  - Phase 3.3: Evaluate zero-training baselines & controls (`B0`, `B1`, `B2`, `C0`) + Adversarial Review #3.
  - Phase 3.4–3.6: `M3_prompt_baking`, `C1`, `B3`, `B4`, ablations `A1`–`A7`, sensitivity `S1`–`S2`, `G1` thinking/mechanistic evals.
  - Phase 4: Paper PDF, X/Twitter & NeurIPS poster diagrams, interactive GitHub Pages site, final audit.

## Completed vs. Active vs. Planned Runs

| Run ID | Status | Key Difference | Highlights / Notes |
|---|---|---|---|
| `M1_oct` (seed 42) | **Planned NEXT (1st GPU run)** | Open Character Training (DPO+NLL + Introspective SFT), full 32-layer Qwen3.5 backbone | Starts FIRST after Phase 2 tests & `prepare-data` |
| `M2_opcd` (seed 42) | **Planned 2nd GPU run** | On-policy rollouts + merged top-256 reverse KL (150 steps = 1,200 rollouts) | Runs immediately after `M1_oct` |
| `B0`, `B1`, `B2`, `C0` | Planned (Phase 3.3) | Zero-training baselines/oracle/steering/random control | Unlocks blind A/B & capability deltas vs. `M1_oct` & `M2_opcd` |
| `M3_prompt_baking`, `C1`, `B3`, `B4` | Planned (Phase 3.4) | Prompt Baking (+ Pursuit), neutral control, MLP script SFT, off-policy CE distill | Completes main methods, controls & classic baselines |
| `A1`–`A7`, `S1`–`S2`, `G1` | Planned (Phases 3.5–3.6) | KL direction, canon RAG, OCT stages, DeltaNet freeze, half-baking, 3 seeds, rank/LR, thinking+ablation | Causal ablations & sensitivity analysis |

## Estimated Time Remaining
- Phase 0 + 1 finish: ~10–15 minutes
- Phase 2 codebase + TDD: ~45–60 minutes
- Phase 3.1–3.2 first milestone (`M1_opcd` + `B0–C0`): ~5–6 GPU hours
- Full matrix + Phase 4 paper/UI/audit: ~35–42 GPU hours total (well within 1-week budget)
