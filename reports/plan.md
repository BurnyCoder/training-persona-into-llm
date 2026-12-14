# Master Research & Implementation Plan

**Project:** System-Prompt-Free Persona Internalization in `Qwen/Qwen3.5-4B` (Pinkie Pie & Nanachi)  
**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Last Updated:** 2026-12-14  
**Status:** **`M1_oct_nanachi` (Nanachi, Pure Constitutional OCT, seed 42) Stage 1 + Stage 2 COMPLETE, published on Hugging Face (`BurnyCoder/nanachi-qwen35-4b-m1-oct-nanachi-seed42`), live in the multi-persona local Chat Studio (`/chat`), and RunPod H100 cleanly terminated (`$0/hr`); `M1_oct` (Pinkie Pie) Stage 1 COMPLETE / Stage 2 PAUSED; formal held-out Gemma-4 evaluations for both personas and remaining matrix runs postponed for a future session.**

---

## 1. Objective & Scope
Internalize rich fictional personas — primary **Pinkie Pie** (*My Little Pony: Friendship is Magic*) and cross-persona Pure Constitutional OCT replication **Nanachi** (*Made in Abyss*) — directly into the weights of **`Qwen/Qwen3.5-4B`** so they respond authentically to *any* prompt (everyday chat, math, Python coding, science, creative writing, serious emotional support, multi-turn chat, and adversarial persona-override prompts) with **zero system prompt**, while keeping general reasoning and instruction-following degradation within $\Delta_{\text{cap}} \ge -5.0\text{ pp}$ relative to the unprompted base model.

## 2. Hardware, Storage & Reproducibility Architecture
- **Compute:** Local NVIDIA GeForce RTX 5070 Laptop GPU (`8151 MiB` VRAM, Blackwell `sm_120`, `triton-windows==3.9.0.post30` enabling `kernels-community/fla`) + on-demand RunPod `NVIDIA H100 80GB HBM3` (`sm_90`) for accelerated training (`~4.2×` training speedup, verified cross-hardware parity `mean_abs_loss_diff = 0.00165` across `127` Stage-1 steps; pod terminated immediately after completion).
- **Storage:** Repo & local `.venv` (Python 3.12 via `uv`) in `c:\Users\Happy\Documents\projects\training-pinkie-pie-persona-into-llm`; shared HF cache in `D:\AI\shared\huggingface`; heavy checkpoints & caches in `D:\AI\training-pinkie-pie-persona-into-llm`.
- **Models (100% Local Open-Weights, Apache-2.0, Ungated — All Cached on `D:\AI`):**
  - Student & Frozen Prompted Teacher (shared-base via `peft` `disable_adapter()`): **`Qwen/Qwen3.5-4B`** (4-bit NF4, `bfloat16` compute; 32 text layers = 24 Gated DeltaNet `linear_attention` + 8 `full_attention`; `visual` tower skipped via `AutoModelForCausalLM`).
  - Independent Cross-Family Blind Judge: **`google/gemma-4-E4B-it`** (4-bit NF4 with proactive fp32 CPU offload for Per-Layer Embeddings on 8 GB GPUs; single-token logprob-weighted scoring + exact A/B position swapping; verified `99.99%` digit mass).
  - Inter-Judge Calibration Partner: **`google/gemma-4-E2B-it`** (50-prompt audit slice reporting Cohen's $\kappa$ and Spearman $\rho$).

## 3. Staged Roadmap & Execution Order
1. **[DONE] Phase 0 — Environment & Repo Scaffolding:** `uv` Python 3.12 + PyTorch `cu128` (`sm_120`) + `transformers==5.27.1` + `peft==0.22.0` + `trl==1.20.0` + `bitsandbytes==0.50.2` + `triton-windows`, CUDA + `Qwen/Qwen3.5-4B` + `Gemma-4-E4B-it` smoke tests, GitHub repo (`BurnyCoder/training-persona-into-llm`), HF collection (`BurnyCoder/pinkie-pie-persona-llm-6b1c247371b3962897e6536a`).
2. **[DONE] Phase 1 — Literature Review, SoTA Review & Preregistration:** `reports/literature-review.md`, `reports/state-of-the-art-review.md`, `reports/preregistration.md`, `reports/planned-runs.md`, `reports/plan.md`, `reports/progress.md`, initial `README.md`, and Adversarial Review #1 (`reports/reviews/review-01-preregistration.md`).
3. **[DONE] Phase 2 — Core Modular Codebase, Dashboard, Chat Studio, Reporting & TDD:** Complete `src/`, live monitoring dashboard (`/`), Pinkie Pie Chat Studio (`/chat` + persistent Previous Chats tab + Terminal REPL), `27/27` passing unit tests, and Adversarial Review #2 (`reports/reviews/review-02-code-and-methodology.md`).
4. **[PARTIAL — STAGE 1 DONE / STAGE 2 PAUSED] Phase 3.1 — Open Character Training FIRST (`M1_oct`, Pinkie Pie, seed 42):**
   - Done: `prepare-data`, dual stylometric classifiers (`0.7378` / `0.9992` test ROC-AUC), `1,200` DPO pairs (`724` clean), `180` introspection trajectories (`179` loop-sanitized), and **`M1_oct` v1 Stage 1 DPO+`0.5×NLL` (`182/182` steps)** saved to `M1_oct_seed42_stage1_dpo/final_adapter`.
   - Postponed: Finish Stage 2 Introspective SFT (`69` steps, ~16 min), upload `M1_oct` to HF collection, evaluate head-to-head against `B1_base_system_prompt`, and write post-eval Adversarial Review.
5. **[TRAIN & PUBLISH DONE / EVAL POSTPONED] Phase 3.1-nanachi — Cross-Persona Pure Constitutional OCT (`M1_oct_nanachi`, seed 42):**
   - Done: Fact-checked `configs/nanachi_constitution.yaml`, multi-persona codebase + dynamic `/chat` & `/` UI (`PRs #15, #17, #18, #19, #20`, `38/38` unit tests), leak-free prompt pools, OpenRouter `qwen/qwen4-35b-a3b` DPO cache (`610` valid pairs, `$0.30`), full Stage 1 DPO (`154/154` steps) + Stage 2 Introspective SFT (`69/69` steps, `180/180` loop-free trajectories) on H100, Hugging Face publication ([`BurnyCoder/nanachi-qwen35-4b-m1-oct-nanachi-seed42`](https://huggingface.co/BurnyCoder/nanachi-qwen35-4b-m1-oct-nanachi-seed42)), verified RunPod termination (`$0/hr`), and Adversarial Reviews #3 & #4.
   - Postponed: Formal cross-family Gemma-4-E4B/E2B held-out evals (`B0`, `B1`, `M1_oct_nanachi`) & HF model-card metric update.
6. **[POSTPONED] Phase 3.2 — On-Policy Context Distillation SECOND (`M2_opcd`, seed 42):** Train `M2_opcd` (on-policy merged top-256 reverse KL, 150 steps = 1,200 rollouts), upload adapter to HF collection, evaluate `M2_opcd`, run `backfill-pairwise` (`M1_oct` vs. `M2_opcd`), and write post-eval review.
7. **[POSTPONED] Phase 3.3 — Zero-Training Baselines & Controls:** Evaluate `B0_base_unprompted`, extract quality-filtered Persona Vectors across all 32 layers, evaluate `B2_activation_steering` and `C0_random_vector_control`.
8. **[POSTPONED] Phase 3.4 — Prompt Baking & Trained Baselines/Controls:** Train & evaluate `M3_prompt_baking` (+ Round-2 Prompt Pursuit), `C1_neutral_sft_control`, `B3_script_sft`, `B4_offpolicy_sft_distill`, pushing after each run; post-eval review.
9. **[POSTPONED] Phase 3.5–3.6 — Ablations, Sensitivity & Mechanistic Generalization:** Run `A1`–`A7` ablations/hybrid/half-baking sweep, multi-seed (`137, 2026`) & LoRA rank/LR sensitivity sweeps (`S1`–`S2`), zero-shot `enable_thinking=True` & counterfactual Persona Vector directional ablation (`G1`); post-eval review.
10. **[POSTPONED] Phase 4 — Paper, Diagrams, Interactive GitHub Pages UI & Final Independent Audit:** Regenerate every table/figure/diagram from `results/` via `uv run python -m src.reporting.build_all`, compile NeurIPS-formatted `reports/paper.pdf` + `reports/summary.md`, produce X/Twitter and NeurIPS conference poster diagrams, deploy interactive GitHub Pages UI (`docs/`), run final independent audit.
