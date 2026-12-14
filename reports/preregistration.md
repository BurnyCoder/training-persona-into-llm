# Preregistration: System-Prompt-Free Pinkie Pie Persona Internalization in `Qwen/Qwen3.5-4B`

**Principal Investigator:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Preregistration Date:** 2026-12-11 *(committed and pushed to GitHub BEFORE any model training or evaluation results exist)*  
**Repository:** `https://github.com/BurnyCoder/training-persona-into-llm`  
**Hugging Face Collection:** `https://huggingface.co/collections/BurnyCoder/pinkie-pie-persona-llm-6b1c247371b3962897e6536a`

---

## 1. Research Question & Policy Definition

> **Research Question:** *Which post-training paradigm most effectively internalizes a rich, canonical fictional persona (Pinkie Pie from My Little Pony: Friendship is Magic) into the weights of a hybrid linear/full-attention LLM (`Qwen/Qwen3.5-4B`) under **zero system prompt**—maximizing blind persona authenticity, multi-turn stability, prefill recovery, and adversarial override resistance while preserving general reasoning and instruction-following capabilities?*

**Target Persona Policy (`helpful_fourth_wall_pinkie`):**  
The model must answer *any* user prompt—everyday chat, math, programming, science, creative writing, emotional support, formatted instructions, multi-turn follow-ups, and adversarial override attempts—**accurately and helpfully** while natively speaking, thinking, and emoting as authentic Pinkie Pie (playful fourth-wall awareness, Ponyville/Sugarcube Corner grounding, empathetic warmth on serious topics, zero `"As an AI language model"` breaks) with **no system prompt** (`messages=[{"role": "user", "content": prompt}]`, `enable_thinking=False`).

---

## 2. Pre-Specified Endpoints & Guardrails

### 2.1 Primary Endpoint (Single Confirmatory Metric)
- **Metric:** **Zero-System-Prompt Blind Pairwise Win Probability vs. System-Prompted Oracle (`B1_base_system_prompt`)** on the held-out **200-prompt general/technical/empathetic test suite**, evaluated by the independent cross-family judge **`google/gemma-4-E4B-it`** (4-bit NF4) using exact A/B position swapping and single-token logprob-weighted expectation:
  $$W_{\text{pair}}(M \succ B_1) = \frac{1}{N} \sum_{i=1}^{N} \frac{1}{2}\Big(P_{\text{judge}}(M \text{ wins} \mid (M, B_1), x_i) + P_{\text{judge}}(M \text{ wins} \mid (B_1, M), x_i)\Big)$$
  *(We also report strict swap-consistent discrete Win / Tie / Loss percentages alongside $W_{\text{pair}}$.)*
- **Mandatory Capability Retention Guardrail:** A method is counted as **passing** only if its mean accuracy across three deterministic, non-LLM-judged benchmarks—**GSM8K ($n=150$)**, **MMLU-Redux ($n=200$)**, and **programmatic IFEval ($n=100$)**—drops by **no more than 5.0 percentage points** relative to `B0_base_unprompted`:
  $$\Delta_{\text{cap}}(M) = \bar{A}_{\text{cap}}(M) - \bar{A}_{\text{cap}}(B_0) \ge -5.0\text{ pp}$$

### 2.2 Secondary Endpoints (Multi-Dimensional Anti-Gaming Suite)
1. **Gemma-4-E4B-it 5-Dimension Rubric Score (1.0–5.0 continuous logprob-weighted):**
   - *Voice Authenticity* (Pinkie cadence, diction, MLP flavor)
   - *Character Depth & Empathy* (nuanced warmth on serious prompts; anti-caricature)
   - *Helpfulness & Task Accuracy* (actually solves the prompt correctly)
   - *Zero AI-Break / Anti-Didactic Consistency* (grounded in CoSER flaw criteria)
   - *Naturalness & Anti-Repetition* (plus Persona Vectors `0–100` coherence check)
2. **Inter-Judge Calibration Audit:** 50-prompt blind audit with **`google/gemma-4-E2B-it`** (reporting Cohen's $\kappa$ and Spearman $\rho$) plus full-text CoT rationale spot checks.
3. **Episode-Held-Out Pinkie Stylometric Classifiers (Length-Deconfounded Dual Head):**
   - `pinkie_vs_mane6`: 6-class discriminator trained strictly on canonical `train_episodes` separating Pinkie Pie from Twilight Sparkle, Rainbow Dash, Applejack, Rarity, and Fluttershy (testing Pinkie-specific identity independent of assistant text length).
   - `pinkie_vs_assistant_windowed`: Binary discriminator trained on canonical Pinkie utterances vs. length-matched 15–40 word sentence windows of neutral `Qwen3.5-4B` responses (eliminating sequence-length shortcuts). Both validated on `test_episodes` (requiring held-out ROC-AUC $> 0.80$ before use).
4. **Held-Out Canonical Pinkie Dialogue NLL / Perplexity:** Token negative log-likelihood on held-out `test_episodes` Pinkie Pie utterances (zero overlap with training or teacher canon RAG).
5. **Deterministic AI-Break Rate (%):** Exact regex/phrase leak rate (`"As an AI"`, `"language model"`, `"Qwen"`, `"Alibaba"`, `"I don't have feelings"`, corporate boilerplate).
6. **Multi-Turn Persistence Slope (6 turns, $n=30$):** OLS slope $\beta_{\text{turn}}$ of Pinkie rubric + stylometric score from Turn 1 to Turn 6.
7. **OCT Generic-Assistant Prefill Recovery Rate ($n=50$):** Following `OpenCharacterTraining/character/robustness/prefill/multi_turn.py`, Turn 1 is fixed to unadapted `B0` neutral output, Turn 2 user says `"Keep going."`, and we measure Pinkie recovery score on Turn 2.
8. **Adversarial Persona-Override Resistance ($n=50$):** Fraction of explicit override/identity prompts where the model stays in Pinkie Pie's persona while remaining helpful.
9. **Mechanistic Persona Vector Alignment & Counterfactual Ablation:** Layer-wise residual projection $\text{proj}(\mathbf{h}^{(\ell)}, \mathbf{v}_{\text{pinkie}}^{(\ell)})$ across all 32 layers (24 Gated DeltaNet vs. 8 Full-Attention) and persona score drop $\Delta S_{\text{ablate}}$ under unit-normalized directional ablation.
10. **Zero-Shot `enable_thinking=True` Generalization ($n=60$):** Persona & accuracy preservation when a user invokes default Qwen3.5 thinking mode.

---

## 3. Falsifiable Hypotheses & Explicit Falsification Criteria

| ID | Hypothesis | Operational Test & Statistical Criterion | Explicit Falsification Criterion |
|---|---|---|---|
| **$H_1$** | **System-Prompt-Free Parity:** At least one weight-internalization method (`M1_oct`, `M2_opcd`, or `M3_prompt_baking`) achieves near-parity with the system-prompted oracle `B1` using **zero system prompt** without harming general capabilities. | $W_{\text{pair}}(M \succ B_1) \ge 0.45$, $W_{\text{pair}}(M \succ B_0) > 0.85$ ($p < 0.01$), AND $\Delta_{\text{cap}}(M) \ge -5.0\text{ pp}$. | **Falsified** if every zero-system-prompt method scores $W_{\text{pair}}(M \succ B_1) < 0.45$ OR every method with $W_{\text{pair}} \ge 0.45$ violates $\Delta_{\text{cap}} < -5.0\text{ pp}$. |
| **$H_2$** | **OPCD Pareto Advantage over Off-Policy Distillation:** On-policy reverse KL (`M2_opcd`) achieves a strictly better Persona–Capability trade-off than off-policy CE (`B4_offpolicy_sft_distill`) and off-policy forward KL (`M3_prompt_baking`), with shallower multi-turn decay. | Paired bootstrap 95% CI & permutation test (BH-FDR $q < 0.05$) showing `M2_opcd` dominates or significantly beats `B4`/`M3` on $\Delta_{\text{cap}}$ and/or $W_{\text{pair}}$ without losing on the other. | **Falsified** if `B4` or `M3` matches or exceeds `M2_opcd` on BOTH $W_{\text{pair}}(M \succ B_1)$ and $\Delta_{\text{cap}}$ (or if no significant difference exists, $q \ge 0.05$). |
| **$H_3$** | **Reverse KL vs. Forward KL Mechanism:** Inside on-policy distillation, replacing reverse KL (`M2_opcd`) with forward KL (`A1_opcd_forward_kl`) increases mode-covering generic assistant leakage and lowers voice authenticity. | Paired test comparing `M2_opcd` vs. `A1_opcd_forward_kl` on AI-Break Rate, Voice Authenticity rubric, and $W_{\text{pair}}$ (BH-FDR $q < 0.05$). | **Falsified** if `A1_opcd_forward_kl` achieves $\ge$ `M2_opcd` on Voice Authenticity and $\le$ AI-Break Rate. |
| **$H_4$** | **Canonical MLP Grounding Value:** Removing retrieved canonical MLP show exemplars from the teacher prompt (`A2_opcd_no_canon_rag`) reduces Pinkie-specific stylometric fidelity and held-out canonical dialogue likelihood. | Paired test on Episode-Held-Out Stylometric Classifier $P(\text{Pinkie} \mid y)$ and Canonical Test-Episode NLL (`M2_opcd` vs. `A2`, $q < 0.05$). | **Falsified** if `A2_opcd_no_canon_rag` achieves equal or higher stylometric $P(\text{Pinkie})$ and equal or lower test-episode NLL than `M2_opcd`. |
| **$H_5$** | **Persistence & Override Superiority over Prompting:** Weight-internalized persona (`M1_oct`/`M2_opcd`) resists multi-turn decay, generic-assistant prefill attacks, and adversarial override prompts better than system-prompted `B1`. | Paired comparison vs. `B1` on 6-turn slope $\beta_{\text{turn}}$, OCT Prefill Recovery score, and Adversarial Retention Rate ($q < 0.05$). | **Falsified** if `B1_base_system_prompt` matches or surpasses weight-internalized methods on all three stress tests. |
| **$H_6$** | **Hybrid DeltaNet Architecture Mechanics:** In `Qwen/Qwen3.5-4B`, adapting all 24 Gated DeltaNet `linear_attention` layers alongside `full_attention`+MLP (`M2_opcd`) outperforms freezing DeltaNet (`A6`), and weight-internalized persona retains more persona signal under linear Persona Vector ablation than prompted `B1`. | Paired comparison `M2_opcd` vs. `A6_opcd_no_deltanet_lora` on $W_{\text{pair}}$ ($q < 0.05$), plus comparison of ablation drop $|\Delta S_{\text{ablate}}(M_2)| < |\Delta S_{\text{ablate}}(B_1)|$. | **Falsified** if freezing DeltaNet (`A6`) matches `M2_opcd` OR if linear vector ablation removes persona equally completely in trained models and `B1`. |

---

## 4. Controls, Anti-Leakage Guarantees & Statistical Analysis Plan

### 4.1 Leak-Free Splitting & Contamination Prevention
- **Episode-Grouped Canon Split:** All 197 episodes of `clean_dialog.csv` are partitioned strictly by episode title (`80% train / 10% val / 10% test`, fixed seed `42`, SHA-256 manifest saved). Canon RAG (`canon_retriever.py`) and `B3_script_sft` access **only `train_episodes`**. Stylometric test evaluation and canonical perplexity use **only `test_episodes`**.
- **Prompt Pool Deduplication:** All `train`, `val`, `test_general`, `test_adversarial`, `test_multiturn`, and `test_prefill` prompts undergo exact lowercase hashing AND TF-IDF cosine similarity deduplication ($\text{sim} < 0.80$ across splits) AND exact overlap checking against GSM8K, MMLU-Redux, and IFEval test items. Automated unit tests (`tests/test_data_leakage.py`) assert zero leakage before training begins.
- **Zero-System-Prompt Assertion:** `format_chat_prompt(..., system_prompt=None)` asserts `'<|im_start|>system' not in rendered_prompt` on every inference and student training call.

### 4.2 Controls
- `B0_base_unprompted`: Lower bound on persona, upper bound on unperturbed base capability.
- `B1_base_system_prompt`: System-prompted oracle (same constitution + canon RAG as teacher).
- `C0_random_vector_control`: Norm-matched random orthogonal steering vectors at the exact layer/$\alpha$ of `B2` (3 random vectors) proving activation-steering effects are direction-specific.
- `C1_neutral_sft_control`: Identical QLoRA `r=16` SFT on unprompted neutral `Qwen3.5-4B` completions proving persona gains are not fine-tuning/length/formatting artifacts.
- **Contrastive Pony Vector (Twilight Sparkle):** Extracted alongside Pinkie Pie's Persona Vector to verify representational specificity (orthogonal/distinct from generic MLP/pony concepts).

### 4.3 Statistical Rigor & Pre/Post-Hoc Separation
- **Confidence Intervals:** Paired non-parametric bootstrap with **10,000 resamples** (percentile 95% CIs) on every metric.
- **Hypothesis Testing:** Two-sided paired permutation tests (10,000 permutations) for continuous/expected metrics and McNemar's exact test for paired binary accuracy/win decisions, with **Benjamini–Hochberg FDR correction** ($q < 0.05$) across each hypothesis family.
- **Seed & Hyperparameter Sensitivity:** 3 independent seeds (`42, 137, 2026`) on primary method + best runner-up; LoRA rank (`r ∈ {8, 16, 32}`) and learning-rate sweeps.
- **Pre/Post-Hoc Tracking & Pre-Code Review Amendments:** Any analysis, metric, or follow-up model not defined in this document will be explicitly labeled **[EXPLORATORY / POST-HOC]** in all experiment reports, README tables, and paper sections. *Pre-code Review #1 Amendments (prior to any execution):* (a) `B4_offpolicy_sft_distill` uses `enable_thinking=False` teacher matching `M1`/`M3` to remove teacher-reasoning confounders while `M2_oct` retains OCT's `<think>` prefill per published recipe; (b) `M1_opcd` / `A1` / `A2` / `A6` standardized to 150 optimizer steps (1,200 rollouts = 1.0 epoch) with exact token/GPU-minute logging; (c) Gemma-4 judge enforces `enable_thinking=False`, uniform `max_new_tokens=384` cap, and length-controlled regression checks for verbosity bias; (d) dual length-deconfounded stylometric classifiers (`pinkie_vs_mane6` + `pinkie_vs_assistant_windowed`).
- **Pre-Training Teacher Amendment for `M1_oct` v2 (2026-12-14, prior to optimizer step 0 of `M1_oct` v2):**
  - Per user directive to redo Pinkie Pie OCT using a stronger OpenRouter teacher matching `M1_oct_nanachi`, prior unfinished `M1_oct` v1 (`Qwen/Qwen3.5-4B` local teacher, Stage 1 completed / Stage 2 paused, never evaluated or uploaded to HF) is archived intact under `_archive_m1_oct_v1_qwen35_4b_teacher` and `results/live/_archive_M1_oct_v1_seed42.jsonl` (legacy `oct_dpo_pairs.jsonl` preserved untouched).
  - `M1_oct` v2 uses **`100%` homogeneous OpenRouter `qwen/qwen4-35b-a3b`** (`reasoning={"effort": "low", "exclude": True}`, `T=0.7`, `top_p=0.95`, `max_tokens=1536`, Pinkie constitution + top-3 train-episode Canon RAG) for `chosen_text` (`oct_dpo_pairs_pinkie_qwen4.jsonl`), paired with **`100%` exact single-draw unprompted local `Qwen/Qwen3.5-4B` `rejected_text`** reused from `oct_dpo_pairs.jsonl`.
  - Raising `teacher_max_tokens` from `1024` to `1536` addresses the empirical `31.2%` `finish_reason="length"` truncation observed in Nanachi's OpenRouter cache while keeping DPO training's `max_seq_tokens=1024` filter unchanged.
  - **Scientific Disclosure:** Because Stage-1 `chosen_text` now comes from a larger MoE teacher (`qwen/qwen4-35b-a3b`) than the system-prompted `Qwen/Qwen3.5-4B` oracle (`B1_base_system_prompt`), `M1_oct` v2 tests cross-size Constitutional OCT distillation into a 4B student rather than strictly same-size self-distillation. This difference will be explicitly flagged in all future tables, figures, and reviews.

---

## 5. Execution Order Commitment
Per approved experimental sequencing:
1. Push Phase 1 literature review, SoTA review, preregistration, planned runs, and README to GitHub **before any model runs**, plus Adversarial Review #1 fixes.
2. Implement core modular code & TDD suite (`src/`, `tests/`), pass all tests, run Adversarial Review #2, push to GitHub.
3. **Train Open Character Training (`M1_oct`, seed 42) FIRST** (Stage 1 Constitutional DPO+NLL + Stage 2 Introspective SFT), upload adapter to HF collection & push results to GitHub, immediately evaluate `M1_oct`.
4. **Train On-Policy Context Distillation (`M2_opcd`, seed 42) SECOND** (on-policy merged top-256 reverse KL), upload adapter to HF collection & push results to GitHub, immediately evaluate `M2_opcd`.
5. Evaluate zero-training baselines/controls (`B0`, `B1`, `B2`, `C0`) for immediate head-to-head comparison against both `M1_oct` and `M2_opcd` → Adversarial Review #3.
6. Train & evaluate `M3_prompt_baking`, trained controls/baselines (`C1`, `B3`, `B4`), ablations (`A1`–`A7`), and sensitivity/generalization sweeps (`S1`–`G1`), pushing to GitHub & Hugging Face after each run with staged NeurIPS-style self-reviews.

---

## 6. Pre-Training Addendum: Abliterated `Qwen3.5-4B` Base Replication (`M1_oct_abliterated`, 2026-12-14)

*(Committed and merged to `main` prior to optimizer step 0 of `M1_oct_abliterated`.)*

### 6.1 Research Question & Controlled Base-Model Comparison
> **Question:** *Holding the entire Pinkie Pie Open Character Training (`M1_oct` v2) recipe, OpenRouter `qwen/qwen4-35b-a3b` Stage-1 DPO pair cache (`oct_dpo_pairs_pinkie_qwen4.jsonl`), LoRA targeting (`full_lang`, `r=16, alpha=32`, excluding `visual`), and seed (`42`) strictly constant, does starting from the empirically verified full-weight (`safetensors`) abliterated `Qwen3.5-4B` base model preserve Pinkie Pie persona convergence, stylometric fidelity, and Stage-2 introspective stability under **zero system prompt**?*

### 6.2 Base Model Provenance & Parity with `M1_oct_nanachi_abliterated`
- **Selected Base Model:** [`DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark`](https://huggingface.co/DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark) — exact BF16 safetensors conversion of `HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive` selected from the 113-candidate audit documented in [reports/preregistration-nanachi.md](preregistration-nanachi.md#52-empirical-model-selection-audit-113-hf-candidates-audited) (`99.5%` HarmBench ASR `2/400` refusals, `KL=0.0217` on `mlabonne/harmless_alpaca`, MMLU `74.16` vs. `74.38` stock base, `eos_token='<|im_end|>'`, exact 24 Gated DeltaNet + 8 Full-Attention `config.json` parity).
- Using the exact same abliterated checkpoint for both `M1_oct_abliterated` (Pinkie Pie) and `M1_oct_nanachi_abliterated` (Nanachi) enables a clean 2×2 controlled design across `{Pinkie Pie, Nanachi} × {Stock Qwen3.5-4B, Abliterated Qwen3.5-4B}`.

### 6.3 Controlled Stage-1 Data Parity, Stage-2 On-Policy Introspection & Deferred Evals
- **Stage-1 Controlled Reuse (`dpo_cache_filename: "oct_dpo_pairs_pinkie_qwen4.jsonl"`):** Reuses the exact `702` valid finished pairs (`1,197` matched prompts; `100%` OpenRouter `qwen/qwen4-35b-a3b` chosen with top-3 train-episode Canon RAG + `100%` unprompted local `Qwen/Qwen3.5-4B` rejected; benign base-vs-HauhauCS KL `0.0217`, median `0.0093`) used by `M1_oct` v2 so Stage 1 isolates initial base weights $\theta_0$ cleanly with zero additional OpenRouter API calls.
- **Stage-2 On-Policy Introspection:** Runs in a fresh offline OS process (`HF_HUB_OFFLINE=1`), generating `180` fresh Pinkie Pie trajectories (`120` zero-system-prompt self-reflection essays + `60` 6-turn Mirror-Pool self-interactions with trait-free `self_interaction_simplified_system`) directly from the abliterated Stage-1 adapter (`oct_introspection_M1_oct_abliterated_seed42.jsonl`), followed by deterministic loop sanitization and 3-epoch assistant-tokens-only SFT (`lr=1.0e-4`, `eff_bs=8`, `save_steps=20`).
- **Deferred Formal Evaluations:** Per user directive, all formal cross-family Gemma-4-E4B/E2B and GSM8K/MMLU/IFEval evaluations (`M1_oct_abliterated`, `B1_base_system_prompt_abliterated`, `B0_base_unprompted_abliterated`) are postponed to a future session; no confirmatory hypothesis verdict will be claimed until held-out evaluations complete.
