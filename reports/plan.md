# Master Research & Implementation Plan

**Project:** System-Prompt-Free Pinkie Pie Persona Internalization in `Qwen/Qwen3.5-4B`  
**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Last Updated:** 2026-12-11  
**Status:** Phase 0 & Phase 1 active (approved plan)

---

## 1. Objective & Scope
Internalize the **Pinkie Pie** persona (*My Little Pony: Friendship is Magic*) directly into the weights of **`Qwen/Qwen3.5-4B`** so that it responds authentically as **Helpful Fourth-Wall Pinkie Pie** to *any* prompt (everyday chat, math, Python coding, science, creative writing, serious emotional support, multi-turn chat, and adversarial persona-override prompts) with **zero system prompt**, while keeping general reasoning and instruction-following degradation within $\Delta_{\text{cap}} \ge -5.0\text{ pp}$ relative to the unprompted base model.

## 2. Hardware, Storage & Reproducibility Architecture
- **Compute:** NVIDIA GeForce RTX 5070 Laptop GPU (`8151 MiB` VRAM, Blackwell `sm_120`), 31.3 GB RAM.
- **Storage:** Repo & local `.venv` (Python 3.12 via `uv`) in `c:\Users\Happy\Documents\projects\training-pinkie-pie-persona-into-llm`; shared HF cache in `D:\AI\shared\huggingface`; heavy checkpoints & caches in `D:\AI\training-pinkie-pie-persona-into-llm`.
- **Models (100% Local Open-Weights, Apache-2.0, Ungated):**
  - Student & Frozen Prompted Teacher (shared-base via `peft` `disable_adapter()`): **`Qwen/Qwen3.5-4B`** (4-bit NF4, `bfloat16` compute; 32 text layers = 24 Gated DeltaNet `linear_attention` + 8 `full_attention`; `visual` encoder frozen).
  - Independent Cross-Family Blind Judge: **`google/gemma-4-E4B-it`** (4-bit NF4, loaded strictly after student unload; single-token logprob-weighted scoring + exact A/B position swapping).
  - Inter-Judge Calibration Partner: **`google/gemma-4-E2B-it`** (50-prompt audit slice reporting Cohen's $\kappa$ and Spearman $\rho$).

## 3. Staged Roadmap & Execution Order
1. **Phase 0 — Environment & Repo Scaffolding:** `uv` Python 3.12 + PyTorch `cu128` (`sm_120`) + `transformers>=5` + `peft` + `trl` + `bitsandbytes`, CUDA + `Qwen/Qwen3.5-4B` smoke test, GitHub repo (`BurnyCoder/training-pinkie-pie-persona-into-llm`), HF collection (`BurnyCoder/pinkie-pie-persona-llm-6b1c247371b3962897e6536a`).
2. **Phase 1 — Literature Review, SoTA Review & Preregistration:** Complete `reports/literature-review.md`, `reports/state-of-the-art-review.md`, `reports/preregistration.md`, `reports/planned-runs.md`, `reports/plan.md`, `reports/progress.md`, initial `README.md`; push to GitHub BEFORE any results exist; conduct Adversarial Review #1 (`reports/reviews/review-01-preregistration.md`).
3. **Phase 2 — Core Modular Codebase, Dashboard, Reporting & TDD:** Implement `src/` (`pipeline.py`, `utils/`, `data/`, `training/`, `interp/`, `eval/`, `dashboard/`, `reporting/`), comprehensive `tests/` (data leakage, chunked/top-256 KL numerical equivalence, `disable_adapter()` invariance, layer 1-offset hook verification, zero-system-prompt guard, checkpoint resume, report regeneration), pass all tests, push via feature branches/PRs, conduct Adversarial Review #2.
4. **Phase 3.1 — Train Open Character Training FIRST (`M1_oct`, seed 42):** Run `prepare-data`, train dual length-deconfounded stylometric classifiers, generate OCT teacher/student DPO pairs, train `M1_oct` (Stage-1 Constitutional DPO+NLL + Stage-2 Introspective SFT) as the VERY FIRST GPU training run, upload adapter to HF collection, push to GitHub, evaluate `M1_oct`.
5. **Phase 3.2 — Train On-Policy Context Distillation SECOND (`M2_opcd`, seed 42):** Train `M2_opcd` (on-policy merged top-256 reverse KL, 150 steps = 1,200 rollouts), upload adapter to HF collection, push to GitHub, evaluate `M2_opcd`.
6. **Phase 3.3 — Zero-Training Baselines & Controls:** Evaluate `B0_base_unprompted`, `B1_base_system_prompt`, extract quality-filtered Persona Vectors across all 32 layers, evaluate `B2_activation_steering` and `C0_random_vector_control`; push to GitHub + HF; Adversarial Review #3.
7. **Phase 3.4 — Prompt Baking & Trained Baselines/Controls:** Train & evaluate `M3_prompt_baking` (+ Round-2 Prompt Pursuit), `C1_neutral_sft_control`, `B3_script_sft`, `B4_offpolicy_sft_distill`, pushing after each run; Adversarial Review #4.
8. **Phase 3.5–3.6 — Ablations, Sensitivity & Mechanistic Generalization:** Run `A1`–`A7` ablations/hybrid/half-baking sweep, multi-seed (`137, 2026`) & LoRA rank/LR sensitivity sweeps (`S1`–`S2`), zero-shot `enable_thinking=True` & counterfactual Persona Vector directional ablation (`G1`), pushing after each run; Adversarial Reviews #5–6.
9. **Phase 4 — Paper, Diagrams, Interactive GitHub Pages UI & Final Independent Audit:** Regenerate every table/figure/diagram from `results/` via one command (`uv run python -m src.reporting.build_all`), compile NeurIPS-formatted `reports/paper.pdf` + `reports/summary.md`, produce X/Twitter and NeurIPS conference poster diagrams, deploy interactive GitHub Pages UI (`docs/`), update `README.md` and `reports/experiments/`, run final independent audit (`review-07-final-audit.md`) and verification.
