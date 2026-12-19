# Technical Methodology & Design Documentation

**Project:** System-Prompt-Free Persona Internalization in `Qwen/Qwen3.5-4B` (Pinkie Pie & Nanachi)  
**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Last Updated:** 2026-12-19 (independent audit #8)

> **Status:** only Open Character Training (OCT) has been run (four adapters, seed 42). OPCD, Prompt Baking, Persona Vectors and every baseline, control and ablation are implemented but **not run**, and **no formal evaluation exists yet**. The audit findings are in [`docs/audit.md`](audit.md) and [review-08](../reports/reviews/review-08-independent-full-audit.md). The upstream-deviation and preregistration-deviation tables are in the [README](../README.md#3-upstream-deviations-oct-as-run-here-vs-maiya-et-al-2025) (kept there only, to avoid duplication).

---

## 1. Problem Formulation

Let $\pi_{\theta_0}(\cdot \mid c, x)$ be the frozen instruction-tuned model (`Qwen/Qwen3.5-4B`) conditioned on a persona context $c$ and a user query $x$. The context $c$ is one of two:
- the Pinkie Pie constitution plus the top-3 retrieved canonical *My Little Pony: Friendship is Magic* utterances;
- the constitution-only Nanachi persona from *Made in Abyss* (`use_canon_rag: false`).

The goal is a low-rank update $\Delta\theta$ (QLoRA on the 32 text decoder blocks; vision tower not loaded) such that the **context-free** student $\pi_{\theta_0 + \Delta\theta}(\cdot \mid x)$ matches $\pi_{\theta_0}(\cdot \mid c, x)$ on arbitrary prompts. That covers technical, mathematical and coding queries, emotional support, multi-turn dialogue and adversarial persona-override attempts.

The constraint is bounded capability loss, $\Delta_{\text{cap}} \ge -5.0\text{ pp}$, on three benchmarks: a GSM8K subset, MMLU (`cais/mmlu`; preregistered: MMLU-Redux, deviation D1) and a custom IFEval-style set (deviation D2). Two verdicts will be reported: the preregistered one on the point estimate, and one on the lower bound of a paired-bootstrap 95% CI, added before evaluation (preregistration §7 item 1).

Note that the published OCT runs used a **larger teacher** (`qwen/qwen4-35b-a3b`) than the 4B system-prompted reference `B1` (deviation D9). "Matching `B1`" and "matching the teacher" are therefore different targets.

---

## 2. Architecture-Specific Design for `Qwen/Qwen3.5-4B`

The checkpoint's `config.json` declares the multimodal `Qwen3_5ForConditionalGeneration`. This repo loads it as the text-only `AutoModelForCausalLM` (`Qwen3_5ForCausalLM`; decoder blocks at `model.layers`), so the vision tower is never loaded (`src/utils/model_loader.py`).

**Every published adapter is keyed to this text-only module tree.** Loading one into the multimodal class (`model.language_model.layers`) silently loads 0 of its 496 LoRA tensors; this was checked on a meta device in review-08, and the HF-card snippet is fixed accordingly.

The 32-block hybrid backbone has `hidden_size=2560`, `intermediate_size=9216`, `vocab_size=248320` and `full_attention_interval=4`:
- **24 Gated DeltaNet (`linear_attention`) blocks** ([Yang et al., 2024](https://arxiv.org/abs/2412.06464)): indices `{0,1,2, 4,5,6, 8,9,10, 12,13,14, 16,17,18, 20,21,22, 24,25,26, 28,29,30}`.
- **8 full-attention (`full_attention`) blocks:** indices `{3, 7, 11, 15, 19, 23, 27, 31}`.

LoRA (`r=16, α=32`) targets these modules:
- attention projections (`q/k/v/o_proj`);
- DeltaNet mixers (`in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj`);
- MLPs (`gate/up/down_proj`).

Ablation `A6` freezes the DeltaNet mixers. `A6b` restores a comparable trainable-parameter count (r=24).

### 2.1 Shared-Base Execution & VRAM-Aware Inference Scaling
The weights are loaded once in 4-bit NF4 with double quantization and `bfloat16` compute ([Dettmers et al., 2023](https://arxiv.org/abs/2305.14314)). Peak allocated memory per run is in the telemetry table and in `results/run_meta/`.
- **Student pass:** adapter enabled; the prompt has **no** system message (`<|im_start|>user\n{x}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`). The code asserts `'<|im_start|>system' not in rendered_prompt`.
- **Frozen teacher/reference pass:** `with model.disable_adapter(), torch.no_grad():` with the persona context $c$ as the system message.
- **OCT teacher (published runs):** for OCT `M1_oct` v2, `M1_oct_nanachi` and both abliterated runs, `chosen` responses come from `qwen/qwen4-35b-a3b` via OpenRouter (`reasoning={"effort": "low", "exclude": True}`). `rejected` responses are single unprompted completions from the local 4B base. The archived Pinkie v1 used the local prompted 4B as teacher.
- **VRAM-aware inference batching:** `recommend_inference_batch_size` (`src/utils/model_loader.py`) keeps `batch_size=8` (`multiturn=4`) on 8 GB GPUs and scales generation up to `batch_size=60–64` (`multiturn=30`) on GPUs with ≥40 GB. The training microbatch (`per_device_bs=1, eff_bs=8`) and the sampling settings do not change.

### 2.2 Merged Top-256 Renormalized KL (OPCD & Prompt Baking; planned, not run)
This follows `microsoft/LMOps/opcd` (`dp_actor.py`, `core_algos.py`; line references in `src/training/opcd.py`) with the upstream **non-default** options `kl_merge_indice=True, kl_renorm_topk=True`:
1. Given prompt tokens $P$ and $|R|$ response tokens, take the logits that predict the response, at indices `[-|R| - 1 : -1]`.
2. At each position $t$, form the union $\mathcal{V}_t$ of the student's and teacher's top-$K$ token indices ($K=256$, $|\mathcal{V}_t| \le 512$, padded with sentinel `-1`).
3. Gather the student log-probabilities $\ell_\theta(v)$ and teacher log-probabilities $\ell_T(v)$ for $v \in \mathcal{V}_t$. Mask sentinels to $-10^{20}$ and renormalize with a masked `logsumexp`:
   $$\tilde{\ell}(v) = \ell(v) - \operatorname{logsumexp}_{u \in \mathcal{V}_t} \ell(u)$$
4. Compute a **truncated, renormalized approximation** of the token-level KL. It is biased relative to the full-vocabulary KL; the covered probability masses $p_\theta(\mathcal{V}_t)$ and $p_T(\mathcal{V}_t)$ are logged.
   - **Reverse KL (`M2_opcd`, [Ye et al., 2026](https://arxiv.org/abs/2602.12275)):** $\mathcal{L}_{\text{rev}}(\theta) = \frac{1}{|R|} \sum_{t=1}^{|R|} \sum_{v \in \mathcal{V}_t} \exp(\tilde{\ell}_\theta(v)) \big(\tilde{\ell}_\theta(v) - \tilde{\ell}_T(v)\big)$, on untruncated student rollouts (`temperature=1.0, top_k=0, top_p=1.0`).
   - **Forward KL (`M3_prompt_baking` [Bhargava et al., 2024](https://arxiv.org/abs/2409.13697); `A1_opcd_forward_kl`):** $\mathcal{L}_{\text{fwd}}(\theta) = \frac{1}{|R|} \sum_{t=1}^{|R|} \sum_{v \in \mathcal{V}_t} \exp(\tilde{\ell}_T(v)) \big(\tilde{\ell}_T(v) - \tilde{\ell}_\theta(v)\big)$. Prompt Pursuit round $i{+}1$ uses round $i$'s baked adapter as teacher (a second adapter named `teacher`).

Unit tests compare these losses against a dense PyTorch reference (`tests/test_chunked_kl.py`, `tests/test_kl_training_loops.py`).

### 2.3 OCT as Run (Stage 1 DPO + NLL; Stage 2 Introspective SFT)
Stage 1 uses TRL `DPOConfig(loss_type=["sigmoid","sft"], loss_weights=[1.0, 0.5], beta=0.1)`, with the base (adapter disabled) as reference. The per-pair loss is

$$\mathcal{L} = -\log\sigma(\beta\Delta) + 0.5\cdot\overline{\mathrm{NLL}}(y_w), \qquad \Delta = \log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)},$$

where $\overline{\mathrm{NLL}}$ is the per-token mean NLL on the chosen response. This is the DPO+NLL combination of [Pang et al., 2024](https://arxiv.org/abs/2404.19733); upstream OCT uses an NLL weight of 0.1.

The DPO gradient is $-\beta\,\sigma(-\beta\Delta)\,\nabla_\theta\Delta$ ([Rafailov et al., 2023](https://arxiv.org/abs/2305.18290), §4). TRL 1.20 logs $\beta\Delta$ as `rewards/margins`, averaged over the pairs of an optimizer step (audit key `trl_metric_semantics`). For one pair with margin above 10 the weight is $\sigma(-\beta\Delta) < \sigma(-10) = 4.54\times10^{-5}$. In most steps of every published run the batch mean exceeds 10 (finding K2 gives the shares), and in all of those steps the batch accuracy is 1, so every margin is positive. Because $\sigma(-x)$ is convex for $x>0$, $\sigma$ of the mean margin is only a lower bound on the mean per-pair weight (Jensen's inequality), and per-pair margins are not logged. The logs are therefore consistent with, but do not show, Stage 1 behaving mostly like off-policy SFT on the teacher's answers; the `loss_weights` ablation in the README to-do list tests it.

Stage 2 is assistant-tokens-only SFT on loop-sanitized self-reflections (no system turn) and self-chats (which keep only a trait-free system prompt adapted from the three-sentence `i_system` in OCT's [`character/introspection/data.py`](https://github.com/maiush/OpenCharacterTraining); the persona's version is `self_interaction_simplified_system` in `configs/*_constitution.yaml`). It runs in a fresh process and continues the Stage-1 adapter (upstream instead starts a new LoRA on the merged model). The published runs used generation caps of 512/280 tokens, against 2048/1024 upstream (finding K3); future runs use the upstream caps.

---

## 3. Data

<!-- BEGIN AUTO:data_summary -->
- **Canon transcripts** ([`clean_dialog.csv`](https://raw.githubusercontent.com/SmilodonCub/DATA607/master/my-little-pony-transcript/clean_dialog.csv), SHA-256 `d9f250c613a8…`): 197 episodes, split **by episode** into 158 train / 20 val / 19 test. Canon RAG and `B3_script_sft` read train episodes only.
- **Pinkie Pie prompt pools** (cosine-deduplicated across splits): `train` 1200 · `val` 120 · `test_general` 200 · `test_adversarial` 50 · `test_multiturn` 30 · `test_prefill_recovery` 50.
- **Nanachi prompt pools:** `train` 1200 · `constitution_seeds` 35 · `dolly_prompts` 1165 · `test_adversarial` 50.
- **Stage-1 DPO pairs** (teacher `chosen` vs unprompted-base `rejected`): Pinkie v1 (local 4B teacher): 724/1200 valid after the terminal-punctuation filter; Pinkie v2 (35B-A3B teacher): 702/1197 valid after the terminal-punctuation filter; Nanachi (35B-A3B teacher): 610/1166 valid after the terminal-punctuation filter. The trainer drops a few more pairs by length; the pairs actually used per run are in the telemetry table.
<!-- END AUTO:data_summary -->

---

## 4. Anti-Leakage & Anti-Circularity Verification

1. **Episode-grouped canon split.** `clean_dialog.csv` is split by episode title (80/10/10; counts in §3). Neither the canon RAG index nor `B3_script_sft` reads `val` or `test` episodes. At evaluation time, test-episode lines whose two-part-episode partner is a training episode are excluded from the canonical-NLL test set (`src/eval/harness.py` → `exclude_train_partner_episodes` in `src/data/eval_exclusions.py`; counts: audit key `eval_exclusions`). The stylometric classifier sets are not filtered this way.
2. **Prompt pools.** Prompts have zero exact overlap across splits and a maximum cross-split TF-IDF cosine below 0.80. They also have zero 13-gram and exact overlap with the GSM8K test items and the IFEval-style items (`tests/test_data_leakage.py`). Adversarial test items whose template overlaps training prompts are excluded at evaluation time. MMLU (`cais/mmlu`) is not cached locally and is not yet checked. The three live probes are **not** held out: their maximum cosine to training prompts is in `results/audit_cpu_analysis.json → probe_train_similarity`.
3. **Cross-family judge, planned.** `google/gemma-4-E4B-it` ([Gemma Team, 2026](https://arxiv.org/abs/2607.02770)) judges after the student is unloaded from the GPU. Qwen never judges Qwen ([Panickssery et al., 2024](https://arxiv.org/abs/2404.13076) document LLM self-preference). The judge design has these parts:
   - A probability-weighted score $\mathbb{E}[s]=\sum_k k\,P(k)$ over score tokens, as in G-Eval ([Liu et al., 2023](https://arxiv.org/abs/2303.16634)). Items with too little score-token mass are excluded and counted, not imputed.
   - Forward and swapped A/B ordering ([Zheng et al., 2023](https://arxiv.org/abs/2306.05685)).
   - 5-dimension rubrics adapted from CoSER ([Wang et al., 2025](https://arxiv.org/abs/2502.09082)) and PersonaGym ([Samuel et al., 2024](https://arxiv.org/abs/2407.18416)).
   - Calibration against `google/gemma-4-E2B-it` (Cohen's $\kappa$, Spearman $\rho$).
   - Deterministic non-LLM metrics alongside the judge:
     - the 6-class stylometric head (**exploratory**: it failed the 0.80 AUC gate);
     - the windowed head, relabelled **MLP-dialogue-vs-Qwen-prose** (pony AUC near 0.5, so not persona-specific);
     - canonical NLL;
     - GSM8K, MMLU (`cais/mmlu`) and the IFEval-style set.
4. **1-offset layer mapping for persona vectors.** `outputs.hidden_states[layer]` for `layer ∈ {1, …, 32}` corresponds to the output of decoder block `layer - 1` (`model.layers[layer - 1]`), following `safety-research/persona_vectors`. This is unit-tested on a toy model (`tests/test_persona_vectors_and_reporting.py`). Caveat: in HF transformers, `hidden_states[32]` is taken after the final RMSNorm, while a forward hook on block 31 sees the pre-norm output.
5. **Statistics.** Counts get exact Clopper–Pearson CIs; means get 10,000-resample (paired) bootstrap CIs. Tests are paired permutation and exact McNemar tests with Benjamini–Hochberg FDR control per hypothesis family. All are implemented in `src/eval/stats.py` and `src/eval/analysis.py`, unit-tested on synthetic inputs (`tests/test_eval_and_stats.py`, `tests/test_preregistered_analysis.py`, `tests/test_audit_analysis.py`), and matched scipy/statsmodels in the audit #8 spot check. Per-item results are saved, so every paired test can be recomputed from `results/`.
