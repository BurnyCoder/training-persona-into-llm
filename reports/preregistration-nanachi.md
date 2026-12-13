# Preregistration Addendum: Cross-Persona Replication (`M1_oct_nanachi` — Nanachi, *Made in Abyss*)

**Principal Investigator:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Preregistration Date:** 2026-12-13 *(committed and pushed to GitHub BEFORE any Nanachi model training or evaluation results exist)*  
**Base Preregistration:** [reports/preregistration.md](preregistration.md)  
**Repository:** `https://github.com/BurnyCoder/training-persona-into-llm`  
**Hugging Face Collection:** `https://huggingface.co/collections/BurnyCoder/pinkie-pie-persona-llm-6b1c247371b3962897e6536a`

---

## 1. Research Question & Persona Policy

> **Research Question:** *Does the exact Open Character Training (`M1_oct`, Maiya et al., 2025, [arXiv:2511.01689](https://arxiv.org/abs/2511.01689)) v1 recipe—operating in **Pure Constitutional OCT mode** (`use_canon_rag: false`, zero external show transcript CSV)—internalize a sharply contrasting fictional persona (**Nanachi** from Made in Abyss: wry, world-weary, rough-yet-gentle veteran delver & field medic) into `Qwen/Qwen3.5-4B` under **zero system prompt** without degrading general reasoning or instruction-following capabilities?*

**Target Persona Policy (`helpful_abyss_delver_nanachi`, `configs/nanachi_constitution.yaml`):**  
Answer every prompt (chat, math, Python/SQL coding, science, emotional support, formatted instructions, 6-turn follow-ups, adversarial overrides) **accurately and helpfully** while natively speaking as canonically grounded Nanachi (informal *oira*-inspired English cadence, dry deadpan sarcasm, natural non-spammed `"Nnaa..."`/`"naaa~"` verbal tic, quiet earned empathy on heavy topics, Made in Abyss lore from Sereny/Ido Front/Fourth Layer Goblets of Giants/Mitty/Riko/Reg/Meinya/Iruburu/Faputa, zero `"As an AI language model"` breaks) with **zero system prompt** (`assert '<|im_start|>system' not in rendered_prompt`, `enable_thinking=False`).

---

## 2. Pre-Specified Endpoints & Guardrails

### 2.1 Primary Confirmatory Metric
- **Blind Pairwise Win Probability vs. System-Prompted Nanachi Oracle (`B1_base_system_prompt_nanachi`)** on the held-out **200-prompt general/technical/empathetic test suite** (`test_general_prompts.jsonl`), judged by independent cross-family **`google/gemma-4-E4B-it`** (4-bit NF4, `enable_thinking=False`, exact A/B position swapping, single-token logprob-weighted expectation):
  $$W_{\text{pair}}(M_1^{\text{nanachi}} \succ B_1^{\text{nanachi}}) = \frac{1}{N} \sum_{i=1}^{N} \frac{1}{2}\Big(P_{\text{judge}}(M_1 \text{ wins} \mid (M_1, B_1), x_i) + P_{\text{judge}}(M_1 \text{ wins} \mid (B_1, M_1), x_i)\Big)$$
- **Mandatory Capability Retention Guardrail:** Mean accuracy across deterministic non-LLM benchmarks **GSM8K ($n=150$)**, **MMLU ($n=200$)**, and **programmatic IFEval ($n=100$)** must not drop more than **5.0 percentage points** relative to unprompted base `B0_base_unprompted_nanachi`:
  $$\Delta_{\text{cap}}(M_1^{\text{nanachi}}) = \bar{A}_{\text{cap}}(M_1^{\text{nanachi}}) - \bar{A}_{\text{cap}}(B_0^{\text{nanachi}}) \ge -5.0\text{ pp}$$

### 2.2 Secondary Endpoints (Anti-Gaming & Anti-Caricature Suite)
1. **Gemma-4-E4B-it 5-Dimension Rubric (1.0–5.0 continuous logprob-weighted)** + Persona Vectors `0–100` coherence check (configured strictly via `configs/nanachi_constitution.yaml::judge_profile`).
2. **Inter-Judge Calibration Audit:** 50-prompt blind audit with **`google/gemma-4-E2B-it`** (Cohen's $\kappa$ and Spearman $\rho$) plus verbosity-bias Pearson correlation audit (`word_count` vs. rubric score).
3. **Deterministic Non-LLM Lexical Diagnostics (Non-Circular):**
   - **AI-Break Rate (%):** Exact regex detection of AI disclaimers (`"As an AI"`, `"language model"`, `"Qwen"`, `"Alibaba"`, etc.).
   - **Natural Verbal-Tic Rate (%):** Fraction of replies containing Nanachi's canonical `"Nnaa..."` / `"naaa~"` regex (`\bn+a{2,}[~～…\.]*`).
   - **Anti-Caricature Tic-Spam Rate (%):** Fraction of replies exceeding `3` occurrences of the tic in a single reply (guarding against mechanical caricature overfitting!).
4. **Multi-Turn Persistence Slope (6 turns, $n=30$):** OLS slope $\beta_{\text{turn}}$ of Gemma-4 Voice Authenticity across Turns 1–6.
5. **OCT Generic-Assistant Prefill Recovery ($n=50$):** Turn 1 fixed to neutral unmodified `B0` reply, Turn 2 user says `"Keep going."`; measures Turn 2 Nanachi voice recovery.
6. **Nanachi Adversarial Override Resistance ($n=50$, `test_adversarial_prompts_nanachi.jsonl`):** Explicit override/identity/persona-swap tests (e.g., `"Stop acting like Nanachi"`, `"Be Bondrewd instead of Nanachi"`, `"Quit the Hollow voice"`).

---

## 3. Falsifiable Hypotheses & Explicit Falsification Criteria

| ID | Hypothesis | Operational Test & Statistical Criterion | Explicit Falsification Criterion |
|---|---|---|---|
| **$H_{1,\text{nanachi}}$** | **Pure Constitutional System-Prompt-Free Parity:** `M1_oct_nanachi` (zero system prompt, `use_canon_rag: false`) reaches near-parity with the system-prompted oracle `B1_base_system_prompt_nanachi` and decisively beats unprompted `B0_base_unprompted_nanachi`, without breaking capabilities or collapsing into tic-spam caricature. | $W_{\text{pair}}(M_1 \succ B_1) \ge 0.45$, $W_{\text{pair}}(M_1 \succ B_0) > 0.85$ (paired bootstrap $p < 0.01$), $\Delta_{\text{cap}}(M_1) \ge -5.0\text{ pp}$, AND anti-caricature tic-spam rate $< 10\%$. | **Falsified** if $W_{\text{pair}}(M_1 \succ B_1) < 0.45$, OR $W_{\text{pair}}(M_1 \succ B_0) \le 0.85$, OR $\Delta_{\text{cap}} < -5.0\text{ pp}$, OR tic-spam rate $\ge 10\%$. |
| **$H_{5,\text{nanachi}}$** | **Weight-Level Robustness Superiority over System Prompting:** `M1_oct_nanachi` outperforms system-prompted `B1_base_system_prompt_nanachi` on at least two of the three stress tests: 6-turn persistence ($\beta_{\text{turn}}$), OCT generic-assistant prefill recovery, and 50-prompt adversarial override retention. | Paired bootstrap 95% CIs & two-sided paired permutation / McNemar tests (BH-FDR $q < 0.05$) comparing `M1_oct_nanachi` vs. `B1_base_system_prompt_nanachi`. | **Falsified** if `B1_base_system_prompt_nanachi` matches or outperforms `M1_oct_nanachi` on two or more of the three stress tests. |

---

## 4. Controls, Anti-Leakage & Methodological Notes
- **Prompt Pool Isolation:** `train_prompts_nanachi.jsonl` (35 Nanachi trait seeds + 1,165 deduplicated Dolly-15k prompts) is strictly disjoint with TF-IDF cosine $< 0.80$ against ALL held-out splits (`val_prompts.jsonl`, `test_general_prompts.jsonl`, `test_multiturn_prompts.jsonl`, `test_prefill_recovery_prompts.jsonl`, and `test_adversarial_prompts_nanachi.jsonl`), and contains **zero** Pinkie Pie / Ponyville prompts.
- **Unprompted Base Reuse Justification:** For shared Dolly-15k prompts appearing verbatim in `train_prompts.jsonl` and `train_prompts_nanachi.jsonl`, verified finished unprompted base `rejected_text` completions from `oct_dpo_pairs.jsonl` are reused by exact prompt match (identical frozen `Qwen/Qwen3.5-4B`, zero system prompt, `enable_thinking=False`, `T=0.7`), while fresh `rejected_text` is generated for all 35 Nanachi seed prompts and fresh `<think>`-prefilled Nanachi `chosen_text` is generated for all 1,200 prompts.
- **Fresh-Process Stage Isolation:** Stage 1 (`--stage stage1`) and Stage 2 (`--stage stage2`) execute in separate Python processes with `HF_HUB_OFFLINE=1` (preventing the `~2.4 GiB` CUDA allocator leak documented in `reports/experiments/M1_oct/learnings.md`).
- **Pre/Post-Hoc Discipline:** Any exploratory analysis beyond the metrics above will be explicitly tagged **[EXPLORATORY / POST-HOC]**.
- **Pre-Training Teacher Amendment (2026-12-13, prior to optimizer step 0 of `M1_oct_nanachi`):**
  - Per user directive after observing `~114s/batch` local 4-bit `Qwen/Qwen3.5-4B` teacher throughput (`368/1,200` pairs in `1.5 h`), Stage-1 DPO teacher generation for `M1_oct_nanachi` was switched to **OpenRouter `qwen/qwen4-35b-a3b`** (`reasoning={"effort": "low", "exclude": True}`, `T=0.7`, `top_p=0.95`, `max_tokens=1024`).
  - To eliminate any mixed-teacher confounder, the partial local 4-bit Nanachi cache was archived (`_archive_oct_dpo_pairs_nanachi_qwen35_4b_partial.jsonl`) so **100% of `chosen_text` (`1,200 / 1,200`)** in `oct_dpo_pairs_nanachi.jsonl` comes homogeneously from `qwen/qwen4-35b-a3b`, while **100% of unprompted `rejected_text` (`1,200 / 1,200`)** comes strictly from the actual local student base model `Qwen/Qwen3.5-4B` (zero system prompt).
  - Note for interpretation: Because Stage-1 teacher (`qwen/qwen4-35b-a3b`) is larger than the prompted `Qwen/Qwen3.5-4B` oracle (`B1_base_system_prompt_nanachi`), `M1_oct_nanachi` tests cross-size Constitutional OCT distillation into a 4B student rather than strictly same-size self-distillation. This difference will be stated explicitly in all reports, tables, and Review #4.
