# Planned Experiment Run Matrix

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Date:** 2026-12-11 *(Updated 2026-12-14 — `M1_oct_nanachi` Stage 1+2 COMPLETE & published on HF; `M1_oct` Stage 1 COMPLETE; all formal Gemma-4 evaluations and remaining matrix runs postponed per user directive)*  
**Shared Base Model:** `Qwen/Qwen3.5-4B` (`Qwen3_5ForConditionalGeneration`, 4.66B total params; 32 text layers = 24 Gated DeltaNet `linear_attention` + 8 `full_attention`; 4-bit NF4 double-quant, `bfloat16` compute; `visual` tower frozen)  
**Shared Independent Judge:** `google/gemma-4-E4B-it` (4-bit NF4, single-token logprob-weighted + position-swapped) + `google/gemma-4-E2B-it` (50-prompt calibration audit)  
**Inference Protocol (All Trained Models & Unprompted Baselines):** **Zero system prompt**, `enable_thinking=False` (except `G1_thinking_mode_eval` testing zero-shot `enable_thinking=True`).

---

## Complete Run Matrix (Exact Differences Across Every Run)

| Order / Phase | Run ID | Category | Trainable? | Loss / Objective | Data Source | LoRA Modules (`r=16, α=32`) | Teacher Context | Seeds | Est. GPU Time |
|---|---|---|---|---|---|---|---|---|---|
| **3.1 (1st)** | **`M1_oct`** | **Primary Persona Method #1 (FIRST)** | Yes (QLoRA 2-stage) | Stage 1: **DPO ($\beta=0.1$) + NLL (`loss_weights=[1.0, 0.5]`, `182` steps)** *(Stage 1 DONE)*; Stage 2: **Introspective SFT (`69` steps)** *(Paused)* | Stage 1: `<think>`-prefilled teacher chosen vs. `B0` rejected (`724` clean pairs); Stage 2: loop-sanitized essays + Mirror Pool self-chat (`179` trajectories) | Full Lang | Constitution + Top-3 Canon RAG (teacher only) | `42` *(then `137, 2026`)* | ~1.5 h + 0.6 h eval |
| **3.2 (2nd)** | **`M2_opcd`** | **Main Persona Method #2 (SECOND)** | Yes (QLoRA) | On-policy merged top-256 **Reverse KL** (`kl_renorm_topk=True`, 150 steps = 1,200 rollouts) | On-policy rollouts on `train_prompts` ($n=1200$) | Full Lang (24 DeltaNet + 8 Full-Attn + 32 MLP) | Constitution + Top-3 Canon RAG (`enable_thinking=False`) | `42` *(then `137, 2026`)* | ~2.2 h + 0.6 h eval |
| **3.3** | `B0_base_unprompted` | Zero-Train Baseline | No | None | Eval suites only | None | None | — | 0.6 h |
| **3.3** | `B1_base_system_prompt` | Zero-Train Oracle | No | None (in-context prompting) | Eval suites only | None | Constitution + Top-3 Canon RAG (at inference) | — | 0.7 h |
| **3.3** | `B2_activation_steering` | Zero-Train Baseline | No (inference hook) | $\mathbf{h}^{(\ell^*)} + \alpha \mathbf{v}_{\text{pinkie}}^{(\ell^*)}$ | Quality-filtered `val` extraction pairs | None | None at inference | — | 1.0 h |
| **3.3** | `C0_random_vector_control` | Zero-Train Control | No (inference hook) | $\mathbf{h}^{(\ell^*)} + \alpha \mathbf{v}_{\text{rand}}^{(\ell^*)}$ (norm-matched orthogonal) | Random orthogonal vectors | None | None at inference | `42, 137, 2026` | 0.8 h |
| **3.4** | **`M3_prompt_baking`** | **Main Persona Method #3** | Yes (QLoRA 2-round) | Off-policy shifted merged top-256 **Forward KL** + Round-2 **Prompt Pursuit** | Off-policy `T=1.5` teacher trajectories (`train_prompts`) | Full Lang | Constitution + Top-3 Canon RAG (`enable_thinking=False`) | `42` | ~2.2 h + 0.6 h eval |
| **3.4** | `C1_neutral_sft_control` | Trained Control | Yes (QLoRA) | Standard Next-Token CE SFT | Unprompted neutral `B0` responses on `train_prompts` | Full Lang | None | `42` | ~1.0 h |
| **3.4** | `B3_script_sft` | Trained Baseline | Yes (QLoRA) | Standard Next-Token CE SFT | Canonical MLP `train_episodes` (`prev_line -> Pinkie line`) | Full Lang | None | `42` | ~1.0 h |
| **3.4** | `B4_offpolicy_sft_distill` | Trained Baseline | Yes (QLoRA) | Standard Next-Token CE SFT (system prompt stripped) | Offline `enable_thinking=False` teacher responses on `train_prompts` (pure objective control vs. `M2_opcd`/`M3`) | Full Lang | Constitution + Top-3 Canon RAG (`enable_thinking=False`) | `42` | ~1.1 h |
| **3.5** | `A1_opcd_forward_kl` | Ablation | Yes (QLoRA) | On-policy merged top-256 **Forward KL** *(only diff from `M2_opcd`)* | On-policy rollouts on `train_prompts` | Full Lang | Constitution + Top-3 Canon RAG | `42` | ~2.0 h |
| **3.5** | `A2_opcd_no_canon_rag` | Ablation | Yes (QLoRA) | On-policy merged top-256 **Reverse KL** | On-policy rollouts on `train_prompts` | Full Lang | **Constitution ONLY (no canon RAG)** *(only diff from `M2_opcd`)* | `42` | ~2.0 h |
| **3.5** | `A3_oct_dpo_only` | Ablation | Yes (QLoRA) | Stage 1 Constitutional **DPO+NLL only** *(drops Stage 2; already trained in `M1_oct` Stage 1)* | Stage 1 DPO pairs only | Full Lang | Constitution + Top-3 Canon RAG | `42` | ~1.1 h |
| **3.5** | `A4_oct_introspection_only` | Ablation | Yes (QLoRA) | Stage 2 **Introspective SFT only** *(drops Stage 1 DPO)* | Reflections + Mirror Pool self-chat only | Full Lang | Constitution (reflection gen only) | `42` | ~1.0 h |
| **3.5** | `A5_opcd_plus_introspection` | Hybrid Candidate | Yes (QLoRA 2-stage) | `M2_opcd` adapter + Stage-2 OCT **Introspective SFT** | `M2_opcd` + self-reflections / Mirror Pool | Full Lang | Constitution + Top-3 Canon RAG | `42` | ~1.2 h (from `M2_opcd`) |
| **3.5** | `A6_opcd_no_deltanet_lora` | Arch. Ablation | Yes (QLoRA) | On-policy merged top-256 **Reverse KL** | On-policy rollouts on `train_prompts` | **Full-Attn + MLP ONLY (24 DeltaNet layers frozen)** *(only diff from `M2_opcd`)* | Constitution + Top-3 Canon RAG | `42` | ~1.8 h |
| **3.5** | `A7_half_baking_sweep` | Pareto Sweep | No (inference scale) | Adapter scale $\alpha \in \{0.0, 0.25, 0.5, 0.75, 1.0, 1.25\}$ | Eval suites on top trained adapter(s) | Scaled LoRA | None | — | ~1.5 h |
| **3.6** | `S1_seed_sensitivity` | Seed Sensitivity | Yes (QLoRA) | Identical to top method & best runner-up | Identical | Full Lang | Identical | `137, 2026` | ~6–8 h |
| **3.6** | `S2_hparam_sensitivity` | Hparam Sensitivity | Yes (QLoRA) | Primary method with `r ∈ {8, 16, 32}` & `lr ∈ {4e-5, 8e-5, 1.5e-4}` | Identical | Full Lang (varied rank) | Identical | `42` | ~5–6 h |
| **3.6** | `G1_thinking_mode_eval` | Generalization & Mech. | No (inference/hook) | Zero-shot `enable_thinking=True` + counterfactual Persona Vector directional ablation across all 32 layers | General/Math/Adversarial subset | Best trained vs. `B1` vs. `B0` | None (except `B1`) | — | ~1.5 h |
| **3.1-nanachi** | **`M1_oct_nanachi`** | **Cross-Persona OCT Replication (Nanachi) — TRAIN DONE** | Yes (QLoRA 2-stage) | Stage 1: **DPO ($\beta=0.1$) + NLL (`loss_weights=[1.0, 0.5]`, `lr=1.5e-4`, `2` ep, `eff_bs=8`, `154` steps — DONE)**; Stage 2: **Introspective SFT (`lr=1.0e-4`, `3` ep, `eff_bs=8`, `69` steps — DONE)** | Pure Constitutional OCT (`use_canon_rag: false`): OpenRouter `qwen/qwen4-35b-a3b` (`reasoning=low`, excluded) chosen vs. local unprompted `Qwen3.5-4B` rejected (`610` valid pairs, `$0.30`); Stage 2: `180/180` clean essays + 6-turn self-chats | Full Lang | Nanachi Constitution ONLY (`configs/nanachi_constitution.yaml`) | `42` | **Done (`~71m` H100); HF published; eval postponed** |
| **3.3-nanachi** | `B1_base_system_prompt_nanachi` | Zero-Train Oracle (Nanachi) — Postponed | No | None (in-context prompting) | Eval suites (`test_adversarial_prompts_nanachi.jsonl` + shared splits) | None | Nanachi Constitution ONLY (at inference) | `42` | Postponed |
| **3.3-nanachi** | `B0_base_unprompted_nanachi` | Zero-Train Baseline (Nanachi Rubric) — Postponed | No | None | Eval suites (`test_adversarial_prompts_nanachi.jsonl` + shared splits) | None | None | `42` | Postponed |

---

## Publishing & Review Cadence
- **Before any training:** Push Phase 1 (literature review, SoTA review, preregistration, planned runs, README) + Adversarial Review #1; push Phase 2 (`src/`, `tests/` passing) + Adversarial Review #2.
- **After EVERY trained model & evaluation:** Upload LoRA adapter + auto-generated model card to Hugging Face collection `BurnyCoder/pinkie-pie-persona-llm-6b1c247371b3962897e6536a`, update `results/`, `reports/experiments/`, `reports/progress.md`, `README.md`, and push to GitHub.
- **Staged Independent NeurIPS-Style Adversarial Reviews:** `review-01` (preregistration — DONE), `review-02` (code & math — DONE), `review-03-nanachi-design-and-code` (Nanachi design/code — DONE), `review-04-m1-oct-nanachi-training` (Nanachi Stage 1+2 training audit — DONE); post-eval reviews (`M1_oct` vs `B1`, `M1_oct_nanachi` vs `B1`, `M2_opcd`, `M3`, ablations, final paper audit) postponed alongside formal evals.
