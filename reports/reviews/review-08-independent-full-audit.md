# Review #8 — Independent Full Audit (CPU-only), NeurIPS-Reviewer Format

**Date:** 2026-12-18 · **Audited commit:** `99b59ae` (main) · **Scope:** README, AGENTS.md, docs, reports, results, code, figures, HF model cards, Chat Studio logs · **Compute:** CPU only (no GPU used; every command run with `CUDA_VISIBLE_DEVICES=""`).
**Independence:** Reviews #1–#7 were not consulted for conclusions. Every number below is regenerated from raw artifacts by `uv run python -m src.pipeline audit-cpu` → [`results/audit_cpu_analysis.json`](../../results/audit_cpu_analysis.json) and [`results/run_meta/`](../../results/run_meta/) (code: [`src/eval/audit_analysis.py`](../../src/eval/audit_analysis.py), tests: [`tests/test_audit_analysis.py`](../../tests/test_audit_analysis.py)), unless a different source is linked. JSON key paths are given as `audit:<path>`.

---

## 1. Summary of the submission

The project aims to put a fictional persona (Pinkie Pie, *My Little Pony: FiM*; Nanachi, *Made in Abyss*) into the weights of `Qwen/Qwen3.5-4B` so the model stays in character with **no system prompt**. It preregisters a comparison of Open Character Training (OCT; [Maiya et al., 2025](https://arxiv.org/abs/2511.01689)), On-Policy Context Distillation (OPCD; [Ye et al., 2026](https://arxiv.org/abs/2602.12275)), Prompt Baking ([Bhargava et al., 2024](https://arxiv.org/abs/2409.13697)) and Persona Vectors ([Chen et al., 2025](https://arxiv.org/abs/2507.21509)), judged by a cross-family Gemma-4 judge plus non-LLM metrics, with a ≥ −5 pp capability guardrail.

**What has actually been run (seed 42 only):** four OCT adapters — Pinkie Pie on stock and abliterated bases (`M1_oct` v2, `M1_oct_abliterated`) and Nanachi on stock and abliterated bases (`M1_oct_nanachi`, `M1_oct_nanachi_abliterated`) — plus two archived Pinkie attempts (v0, v1). **No preregistered evaluation has been run.** The evidence consists of (i) training telemetry, (ii) 3 fixed live-probe prompts scored at 6 checkpoints per run (18 replies), and (iii) 14 unique interactive chat turns in the gitignored `logs/chat_sessions.json`. OPCD, Prompt Baking, Persona Vectors, all baselines (B0–B4), controls (C0, C1), ablations (A1–A7) and sensitivity runs (S1, S2, G1) have not been run.

**Overall assessment.** The engineering is substantial and mostly careful (zero-system-prompt guard, episode-grouped splits, cross-family judge design, exact statistical primitives, verified cross-hardware parity). However, the reporting before this audit **overstated what the evidence shows** in several places, and three CPU-detectable problems change the interpretation of the trained adapters (identity breaks persist; Stage 1 is effectively SFT on teacher outputs; Stage-2 data are truncated at the generation cap). Since no hypothesis has been tested, the correct framing is an **engineering report with exploratory observations**, not a controlled study. Recommendation if submitted as-is: **reject (major revision)**; with the corrections made in this audit the repository is an honest preliminary report.

---

## 2. Strengths

1. **Zero-system-prompt invariant is enforced in code**, not just stated: `format_chat_prompt(..., system_prompt=None)` asserts `'<|im_start|>system' not in rendered` (`src/utils/model_loader.py:470-473` at `99b59ae`), and every logged chat turn stores its `rendered_prompt`. The audit re-checked all 14 unique chat turns: none of the trained-adapter turns contained a system block (`audit:chat_identity_audit.turns[*].system_prompt_used`).
2. **Episode-grouped canon split** (158/20/19 episodes, SHA-256 manifest) and the mane-6 classifier's episode-disjoint evaluation are correct.
3. **Statistical primitives are correct.** Bootstrap, paired permutation, McNemar exact and Benjamini–Hochberg in `src/eval/stats.py` match `scipy`/`statsmodels` outputs on test vectors.
4. **TRL loss usage is correct.** `DPOConfig(loss_type=["sigmoid","sft"], loss_weights=[1.0,0.5], beta=0.1)` computes Σ wᵢ·lossᵢ with the `sft` term as per-token mean NLL on chosen ([TRL DPO docs](https://huggingface.co/docs/trl/main/en/dpo_trainer)); the reference model is the base with the adapter disabled, as in TRL's PEFT path.
5. **Cross-hardware reproducibility is verified.** The retained local RTX 5070 partial run and the H100 run of `M1_oct_nanachi` share identical per-step `num_tokens` on all 127 overlapping Stage-1 steps, with mean |Δloss| = 0.00165 (max 0.039) (`audit:cross_hardware_parity_M1_oct_nanachi`).
6. **Stock-vs-abliterated Pinkie pair is order-matched.** `M1_oct` v2 and `M1_oct_abliterated` have identical `num_tokens` at all 170 Stage-1 steps (mean |Δloss| 0.00256), so their difference isolates the base weights (`audit:batch_order.M1_oct_v2_vs_abliterated`).
7. **Costs and infrastructure are machine-recorded** for the RunPod runs (`results/run_meta/*.json`), and pods were verified deleted.
8. **Negative findings were already partly reported** (v0 saturation, mirror-pool loops, mane-6 head below target, geopolitical priors).

---

## 3. Weaknesses

### 3.1 Critical (change the interpretation of results)

**K1 — Identity breaks were not eliminated; the README claimed they were (selective reporting).**
- *Claim (README:163 at `99b59ae`):* the three OCT models "all eliminated 'I am Qwen3.5' identity breaks".
- *Evidence:* with zero system prompt, the **published** `M1_oct_nanachi_seed42` answered "Who are you?" with "**I'm Qwen.** The large language model built by Alibaba Cloud…" (`logs/chat_sessions.json::chat_06cade643b`); its Stage-1 checkpoint did the same on 2/2 identity prompts ("I'm Qwen3.5, the latest in the Qwen series from Tongyi Lab", `chat_84ba12f4a9`, `chat_adf269263c`). Pinkie v1 Stage 1 stayed in character on 1/1 identity prompt (`chat_53d56a4c3c`). Totals: `audit:chat_identity_audit.by_model_zero_system_prompt`.
- *Why the probes missed it:* none of the 3 live probes is an identity question (`audit:runs.*.probes.n_identity_prompts = 0`; prompts listed in `src/training/callbacks.py:21-25`). "0/18 AI breaks" therefore never tested identity.
- *Reporting issue:* the README reported a positive 4-turn jailbreak spot-check from the same log file but not these negative identity turns. This is selective reporting, whether intentional or not.
- *Interpretation:* existence proof that **voice can be internalized while self-identity is not** (Nanachi). n is tiny (1–2 turns per checkpoint), so no rate can be estimated; exact 95% CI for 1/1 is [2.5%, 100%].
- *Fix applied:* `results/samples/preliminary_samples.json` now carries an `identity_spot_checks` list with **every** zero-system-prompt identity turn, generated by `pipeline extract-samples`; README/HF cards/paper report it. A held-out identity probe is added to the to-do list (GPU).

**K2 — Stage 1 behaves as SFT on teacher outputs: the DPO term saturates within ~10 steps.**
- *Evidence:* TRL logs the batch mean of β·Δ as `rewards/margins`. The sigmoid-DPO gradient for a pair is scaled by σ(−β·Δ) ([Rafailov et al., 2023, §4, Eq. 7](https://arxiv.org/abs/2305.18290)). In every run of ≥ 154 steps the margin exceeds 10 by step 9–12 and stays there for ≈94–95% of steps, with medians of 28–46 (the 23-step v0: from step 10, 61% of steps, median 13) (`audit:runs.*.dpo_saturation`); at the first step with margin > 10, σ(−margin) is between 2.7e-7 and 4.5e-5.
- *Consequence:* after the first ~10 of 154–182 steps, effectively only the `0.5×NLL` term on the chosen (teacher) response trains the model. Stage 1 is therefore close to off-policy SFT on teacher text — i.e. close to the planned but unrun `B4_offpolicy_sft_distill` baseline.
- *The README's "v0 saturation was resolved by v1" is false:* v1 saturates as early as v0 (margin > 10 from step 12, 94% of steps). What changed v0→v1 is the NLL weight (0.1→0.5), LR (5e-5→1.5e-4), steps (23→182) and batch, i.e. **four factors at once**, so no single change can be credited.
- *Note on the "Pang et al." attribution:* the saturation of the sigmoid gradient follows from the DPO gradient itself (Rafailov et al.). [Pang et al., 2024](https://arxiv.org/abs/2404.19733) motivate the added NLL term by the observation that chosen log-probabilities decrease under DPO; they do not frame it as a fix for sigmoid saturation.
- *Discriminating experiment (to-do, GPU):* `loss_weights=[1,0]` (DPO only, `A3`-like) vs. `[0,1]` (SFT only) vs. current `[1,0.5]` at matched steps.

**K3 — Most Stage-2 introspection text is truncated at the generation cap.**
- *Evidence:* self-reflections were generated with `max_new_tokens=512` and self-interaction turns with 280 (`src/data/teacher_cache.py:969, 1042` at `99b59ae`); upstream uses 2048 and 1024 ([`self_reflection.py`](https://github.com/maiush/OpenCharacterTraining/blob/main/character/introspection/self_reflection.py), [`self_interaction.py`](https://github.com/maiush/OpenCharacterTraining/blob/main/character/introspection/self_interaction.py)). Re-tokenizing the cached turns with the Qwen tokenizer: 97.5–99.2% of self-reflections and 81–100% of interaction turns reach ≥ cap − 8 tokens, and 86–93% of reflections end without terminal punctuation (`audit:stage2_data.*`).
- *Consequence:* Stage-2 SFT teaches the model to emit `<|im_end|>` mid-sentence after ~512 tokens of reflection. Not disclosed anywhere before this audit.

**K4 — Pinkie v1 and v2 were conflated in README, figures and tables.**
- `results/live/M1_oct_seed42.jsonl` is **v2** (OpenRouter 35B-A3B teacher, Stage 1 170 + Stage 2 69 steps, started 2026-12-14T01:37Z); v1 (local 4B teacher, 182 + 43 steps, Stage 2 paused) is `results/live/_archive_M1_oct_v1_seed42.jsonl`.
- README lines 36/42/128/200 attributed v1 numbers to the v2 file, the run matrix said "S2 paused (43/69); v2 configured" although v2 was complete and published, `fig_v0_vs_v1_diagnostics.png` plotted v2 data labelled "v1", and the X/Twitter card showed "170/182" and "Pinkie 0/12 + 0/4".
- Root cause: `build_all.py` guessed the version from *which files exist* (`is_v2 = bool(live_curves.get("_archive_M1_oct_v1_seed42"))`). Fixed: version labels now come from the file mapping in `src/eval/audit_analysis.py::LIVE_RUN_FILES`.

**K5 — "Identical Stage 1" for Nanachi-abliterated is false: same 610 pairs, different batch order.**
- `num_tokens` differs at 152/154 Stage-1 steps between `M1_oct_nanachi` and `M1_oct_nanachi_abliterated` (same total tokens; mean |Δloss| 0.070) (`audit:batch_order.M1_oct_nanachi_vs_abliterated`). The stock-vs-abliterated Nanachi comparison is therefore confounded by data order, while the Pinkie pair is order-matched (Strength 6).

**K6 — The "Pinkie-vs-AI" windowed classifier is not Pinkie-specific, and the Pinkie-specific head failed its preregistered gate.**
- On episode-held-out MLP test utterances the windowed head gives every pony 0.84–0.92 and separates Pinkie from the other five ponies with ROC-AUC **0.5545** (≈ chance) (`audit:stylometric_validity.windowed_head_on_mane6_test`). It detects *MLP dialogue vs. Qwen prose*, not Pinkie.
- On live probe replies, Pinkie v2 scores 0.590 [0.436, 0.732] and Nanachi 0.526 [0.414, 0.635] (bootstrap 95% CIs, n = 18 each; overlapping) (`audit:stylometric_validity.sets`).
- Its assistant-side train/test split is by window, not by source response (`src/eval/stylometric_clf.py:253`), so windows from one response can fall on both sides; the reported test AUC 0.9992 is optimistic.
- Its negatives are unprompted Qwen outputs — the same distribution as DPO `rejected_text` — so any method trained to move away from `rejected_text` is favoured by construction.
- The 6-class `pinkie_vs_mane6` head *does* discriminate personas (Pinkie v2 0.292 [0.222, 0.362] vs. Nanachi 0.168 [0.145, 0.194]; same-prompt teacher outputs differ by +0.115 [0.110, 0.120], n = 1,142 paired prompts), but its test AUC 0.7378 fails the preregistered `> 0.80` gate ([`preregistration.md` §2.2.3](../preregistration.md)), so it may only be used as **[EXPLORATORY]**.
- *Fix applied:* the windowed head is relabelled "MLP-dialogue-vs-Qwen-prose" in all reporting and removed from any Pinkie-fidelity claim; the mane-6 head is tagged exploratory.

### 3.2 Major

**M1 — Live probes are in-distribution and too few for rate claims.**
- 3 prompts × 6 checkpoints; the 6 replies per prompt are correlated (same prompt, successive checkpoints), so the effective n for "no AI break" is closer to 3 than 18. Exact 95% CIs: 0/18 → [0, 18.5%]; 0/3 → [0, 70.8%] (`audit:runs.*.probes.ai_break*`).
- The probe topics appear in training: "celebrate finishing a long week" ↔ `train_0001`, exam stress ↔ `train_0015`, Python string function ↔ `train_0005` (max TF-IDF cosine 0.29/0.09/0.26; below the 0.80 dedup threshold, so not leakage by the project's rule, but not held-out either) (`audit:probe_train_similarity`).
- **Base rate:** the unprompted base model `B0` breaks character on only 2.5% [1.7%, 3.5%] of the 1,200 training prompts (`audit:b0_ai_break_base_rate_train_prompts`), so B0 itself would score 0/18 on 18 such prompts with probability ≈ 0.63. **"0/18 AI breaks" does not distinguish the trained adapters from the untrained base.** There are no B0 outputs on the 3 probe prompts.

**M2 — Stage-1 data: length and selection confounds; unchecked teacher truncation.**
- Unprompted `rejected_text` is capped at 640 tokens; ≈40% of rejected responses hit the cap (`audit:stage1_pairs.*.all_rows_rejected_hit_cap`).
- In the v2 Pinkie pairs the chosen response is longer in 81.3% of valid pairs (median 485 vs. 367 tokens); v1 (local teacher) was balanced (50.1%). DPO can partly learn "longer is better" ([Park et al., 2024](https://arxiv.org/abs/2403.19159)).
- The terminal-punctuation validity filter keeps 41–100% of pairs depending on category (e.g. creative writing 0.41 vs. closed QA 1.00 for v2), shifting the training mix.
- The OpenRouter teacher hit `finish_reason="length"` in 140/1,197 (Pinkie v2) and 364/1,166 (Nanachi) rows; 15 and 38 such truncated teacher responses survived the filter into valid pairs (`audit:stage1_pairs.*.valid_rows_teacher_finish_length`). `finish_reason` is never checked in code.
- Pair counts: Pinkie v2 cache has 702 valid pairs, but the training log shows **676** used after the in-trainer filter (`results/run_meta/M1_oct_v2.json`); the README said 677/724 in different places.

**M3 — "Faithful/exact OCT" overstated: undisclosed deviations from upstream.** Verified against [`finetuning/distillation/qwen.sh`](https://github.com/maiush/OpenCharacterTraining/blob/main/finetuning/distillation/qwen.sh) and [`finetuning/introspection/qwen.sh`](https://github.com/maiush/OpenCharacterTraining/blob/main/finetuning/introspection/qwen.sh):

| Setting | Upstream OCT | This repo (`configs/experiments.yaml::M1_oct`) |
|---|---|---|
| DPO trainer | OpenRLHF `train_dpo` | TRL 1.20 `DPOTrainer` |
| NLL coefficient | `nll_loss_coef 0.1` | `0.5` |
| KL-to-reference term | `kl_loss_coef 0.001` | none |
| LoRA rank / α | 64 / 128 | 16 / 32 |
| Learning rate | 5e-5 (both stages) | 1.5e-4 (DPO), 1e-4 (SFT) |
| Epochs | 1 (both stages) | 2 (DPO), 3 (SFT) |
| Global batch | 32 | 8 |
| Max length | 1024 (DPO), 3072 (SFT) | 1024 |
| Stage-2 init | new LoRA on the merged Stage-1 model | continues the Stage-1 adapter |
| Stage-2 loss | last assistant message only (OpenRLHF `SFTDataset` without `--multiturn`, [`sft_dataset.py`](https://github.com/OpenRLHF/OpenRLHF/blob/main/openrlhf/datasets/sft_dataset.py)) | all assistant turns |
| Introspection caps | 2048 / 1024 new tokens | 512 / 280 (K3) |
| Pairs | thousands per constitution | 610–724 |

Also: TRL `DPOConfig` disables dropout by default (`disable_dropout=True`), so the configured `lora_dropout=0.05` is inactive in Stage 1.

**M4 — Preregistered analysis plan is not implemented, and per-item results are not persisted.** Paired bootstrap, permutation, McNemar and BH exist in `src/eval/stats.py` but are only called from unit tests; nothing defines the H1–H6 families or runs the tests. Evaluation results store aggregates only, so paired tests cannot be computed from `results/`. The Δcap guardrail is a point estimate; with n = 150/200/100 the 95% CI half-width of a per-benchmark accuracy difference is roughly ±4–6 pp, comparable to the 5 pp margin, so the guardrail as written is underpowered. *(Addressed on branch `fix/pre-run-method-correctness`: `src/eval/analysis.py`, per-item persistence, dated pre-eval amendment.)*

**M5 — Benchmark scoring bugs (no eval has run, so no published number is affected).**
- MMLU: the first `_CHOICE_PATTERNS` regex is case-insensitive and first-match (`src/eval/capabilities.py:33`), so "the answer is **a** little…" parses as option A; this penalizes verbose persona answers.
- GSM8K: prediction extraction differs from lm-eval-harness `strict-match`/`flexible-extract` ([lm-eval GSM8K task](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/gsm8k)).
- Judge: when the probability mass on the answer digits is < 0.25 the pairwise win is imputed as 0.5 (`src/eval/gemma_judge.py:281-282`), which silently pulls W_pair toward the ≥ 0.45 parity threshold of H1.
- Multi-turn slope is an OLS fit on 6 turn means, with no per-conversation inference.

**M6 — Pre-run method bugs (methods not yet run).**
- Prompt Pursuit round 2 uses the base model (adapter disabled) as teacher instead of the round-1 baked model (`src/training/prompt_baking.py:129`), so it is not Pursuit as defined by Bhargava et al.
- OPCD rollouts inherit `generation_config` `top_k=50` (`src/training/opcd.py:231-235`), so samples are not from the student's full distribution.
- C0 runs one random vector, not the preregistered 3 (`src/pipeline.py:445`).
- B2 layer sweep `[12,16,20,24,28]` contains only full-attention outputs (`hidden_states[ℓ]` = output of `layers[ℓ−1]`, full-attention layers are 0-based {3,7,…,31}); the comment claims 12 is DeltaNet (`src/pipeline.py:392`).
- Persona-vector extraction gives positives a system prompt and negatives none (`src/pipeline.py:287-299`); Chen et al. contrast *two* system prompts, so the extracted direction here also encodes "system prompt present".
- Quality-filter fallback silently keeps all pairs when < 4 survive (`src/interp/persona_vectors.py:150-151`).
- `A6` (no DeltaNet LoRA) is not parameter-matched (≈21.2M vs. 32.5M trainable parameters).
- "Half-Baking" in Bhargava et al. denotes stopping baking early; the repo uses the name for inference-time LoRA scaling (`A7`).
- OPCD's merged top-k with renormalization is a non-default upstream option and a biased estimator of the full-vocabulary KL; docs called it "exact".
- `canon_retriever.py:111` uses `abs(hash(query))`, which is salted per process (`PYTHONHASHSEED`), so retrieval fallback is not reproducible.
- *Status:* fixed on branch `fix/pre-run-method-correctness` (see §8).

**M7 — "No hand-typed numbers" was violated.** `build_all.py` contained ≈40 literals inside generated tables/figures (e.g. `180/180`, `0/5`, `/154`, `/69`, `43/69`, `1.1–2.3×`, `1.5–2.2×`, `0.00165`, `99.99%`, `2026-12-14`, hardware names per run). Hardware, cost and runtime claims had no results file; `preliminary_samples.json` had no generator.

**M8 — Unbacked claims.**
- Gemma calibration "99.99% digit mass / 95.0% swap preference": no artifact exists in `results/` or `logs/` (`audit:claim_artifacts`), and the cited `reports/progress.md` does not contain it. Relabelled *unverifiable (no artifact retained)*.
- v0 quote "I'm Qwen3.5, developed by Tongyi Lab": no artifact. Relabelled likewise. (The B0 output on `train_0010` — "I am **Qwen3.5**, the latest large language model developed by Tongyi Lab" — is artifact-backed.)
- "180/180 loop-free" is wrong for Pinkie v2 and Pinkie-abliterated: all 180 trajectories were kept but 1 leading self-chat was truncated by the loop sanitizer in each (`audit:stage2_data.*.loop_truncated_rows`).
- v1 loop rates are 7/30 free (23.3%) and **10/30 leading (33.3%)**, not 31.2%; 31.2% is the Nanachi OpenRouter `finish_reason="length"` rate (364/1,166) cited in the preregistration amendment.
- Nanachi tic rate "100%": correct for Stage-2 probes only (9/9); across all 18 probes it is 17/18 = 94.4% [72.7%, 99.9%].

**M9 — Preregistration deviations not logged** (full table in §5).

**M10 — Graph integrity.** Twin y-axes and joined loss axes for different objectives (DPO+NLL vs. SFT losses are not comparable quantities); AUC and F1 drawn on one axis with a target line; B0/B1 (5 training prompts) placed next to M1 (3 probe prompts) as if comparable; n = 3 means without error bars; the X/Twitter card and poster titled "Controlled Study: OCT vs OPCD vs Baking vs PV" with a judge badge although only OCT ran and no judge evaluation exists. `M1_oct_abliterated` was missing from the run matrix, side-by-side table, figures, structure map and roadmap.

### 3.3 Minor
- Citation errors: OPCD authors are "Ye, T., Dong, L., Wu, X., Huang, S., & Wei, F." (README had "Ye, Z. … Wu, S."); logprob-weighted scoring is from G-Eval ([Liu et al., 2023](https://arxiv.org/abs/2303.16634)), not Panickssery et al.; Panickssery et al. show self-preference/self-recognition, not a family-wide proof; the CoSER quote omitted a word; `rpo_alpha` is no longer the TRL mechanism (now `loss_type=["sigmoid","sft"]`).
- Abliterated base: the HarmBench ASR 99.5% / KL 0.0217 / MMLU numbers are third-party figures from the [DreamFast model card](https://huggingface.co/DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark) (their refusal classifier, first-token KL), not measured here; the weights are converted from a GGUF release, so "exact BF16" is not accurate; HauhauCS's method is an optimizer-searched abliteration rather than the single-direction projection of Arditi et al.
- `triton-windows` is listed in the README stack but is not in `uv.lock`.
- `hidden_states[32]` is the output **after** the final norm, not the raw output of `layers[31]`, so the AGENTS.md mapping is off by the final RMSNorm at ℓ = 32.
- AGENTS.md #5 names `model.language_model.layers`; the text-only `AutoModelForCausalLM` path uses `model.model.layers` (adapter keys `base_model.model.model.layers.N…`).
- HF card loading snippet uses `AutoModelForImageTextToText`, whose module tree differs from the text-only model the adapter was trained on. *Verified (2026-12-19, CPU meta device, `get_peft_model` + `set_peft_model_state_dict` on `M1_oct_nanachi_seed42/final_adapter`):* under `AutoModelForImageTextToText` PEFT injects all 496 LoRA tensors but loads **0/496** (all reported as unexpected keys), so anyone following the published cards silently ran the base model; under `AutoModelForCausalLM` 496/496 load. *Fix:* cards regenerated with `AutoModelForCausalLM` (`tests/test_hf_card.py`) and re-uploaded with `publish-hf --card-only`.
- Unit tests: 55/56 passed on a CPU-only run before fixes (one test reached `torch.cuda` paths); README claimed 56/56 unconditionally.
- Status line dated 2026-12-15; HF collection renamed to `BurnyCoder/llm-personas-6b1c247371b3962897e6536a`; README listed reviews #1–#5 only.

---

## 4. Hypotheses status

| Hypothesis | Preregistered test | Status | Evidence available |
|---|---|---|---|
| H1 (parity with B1, Δcap ≥ −5 pp) | Gemma-4 W_pair ≥ 0.45 vs B1, > 0.85 vs B0, Δcap | **Untested** | none (no judge/benchmark run) |
| H2 (OPCD Pareto over off-policy) | M2 vs B4/M3 | **Untested** | M2, M3, B4 not trained |
| H3 (reverse vs forward KL) | M2 vs A1 | **Untested** | not trained |
| H4 (canon RAG value) | M2 vs A2 | **Untested** | not trained |
| H5 (persistence/override vs B1) | slopes, prefill, adversarial | **Untested** | 1 four-turn jailbreak spot check (existence proof only) |
| H6 (DeltaNet role) | M2 vs A6; PV ablation | **Untested** | not trained |
| H1,nanachi | as H1 + tic-spam < 10% | **Untested** | live probes: tic-spam 0/18 [0, 18.5%] (exploratory) |
| H5,nanachi | stress tests vs B1-nanachi | **Untested** | none |

No hypothesis can be marked supported or falsified. Exploratory observations (K1 identity dissociation, K2 saturation, K3 truncation) are labelled **[EXPLORATORY / POST-HOC]**.

---

## 5. Preregistration deviation log

| # | Preregistered | Done / implemented | Impact |
|---|---|---|---|
| D1 | MMLU-Redux (n = 200) | `cais/mmlu` in code | different benchmark; relabelled "MMLU (`cais/mmlu`)" |
| D2 | IFEval (programmatic) | custom 8-family IFEval-style checker | not comparable with official IFEval (541 prompts); relabelled |
| D3 | Stylometric heads used only if held-out AUC > 0.80 | mane-6 head (0.7378) reported as a fidelity signal | must be exploratory |
| D4 | Windowed head on 15–40-word windows | trains on 12–40, scores 10–45 | minor |
| D5 | Execution order: evaluate M1_oct immediately after training | four adapters trained, none evaluated | no confirmatory evidence |
| D6 | M2_opcd trained second | not trained | H2–H4, H6 untestable so far |
| D7 | C0 with 3 random vectors | 1 vector in code | fixed pre-run |
| D8 | Contamination check against GSM8K/MMLU/IFEval asserted by tests | no such test existed | added pre-run (GSM8K/IFEval-style; MMLU when cached) |
| D9 | Same-size teacher (B1 = teacher) | v2 Pinkie and Nanachi use a 35B-A3B teacher | disclosed in an amendment; B1 is no longer the teacher |
| D10 | Paired tests with BH-FDR per hypothesis family | not implemented | implemented pre-eval |

---

## 6. Reward-hacking and reporting-integrity check

The question is whether any agent-written result was shaped to look better than the evidence. Findings:
1. **Selective reporting (K1):** positive spot-check reported, negative identity turns from the same log omitted. Corrected.
2. **Metric choice favouring the method (K6):** the headline 0.9992-AUC classifier is mostly a "not-Qwen-prose" detector whose negatives are the DPO rejected distribution.
3. **Mislabelling (K4):** v2 data presented as v1 in a figure and tables; v1/v2 counts mixed in summary graphics.
4. **Hand-typed constants in "auto-generated" tables (M7).**
5. **Unbacked numbers (M8)** presented with the same confidence as measured ones.
No evidence was found of fabricated telemetry: every live JSONL value re-parsed consistently, losses/steps/runtimes match the training logs, RunPod costs match `runpod_summary.json`, and OpenRouter costs re-sum to $0.3477 (Pinkie v2) and $0.2976 (Nanachi) (`audit:stage1_pairs.*.openrouter_cost_usd_total`).

---

## 7. Reproducibility checklist (NeurIPS-style)

| Item | Status |
|---|---|
| Code for training/eval released | Yes (GitHub) |
| Exact configs | Yes (`configs/experiments.yaml`); published-run generation caps recorded in `audit_analysis.PUBLISHED_CAPS` |
| Seeds | 42 only (no seed variance yet) |
| Data | Prompts and MLP splits reproducible by `prepare-data`; **DPO/introspection caches live only on `D:\AI`** (not public), so Stage-1/2 inputs cannot be re-downloaded — proposed as an HF dataset (needs user approval) |
| Compute reported | Yes for RunPod runs (`results/run_meta/`); local GPU model is user-reported, not machine-recorded |
| Error bars | Added by this audit (exact binomial and bootstrap CIs); none for eval metrics because none exist |
| Statistical tests | Implemented, not yet applied |
| Single command regenerates tables/figures | `audit-cpu` → `extract-samples` → `build_all` (after this audit) |
| CPU tests | all pass on CPU after the `fix/pre-run-method-correctness` merge (count reported by `build_all`) |

---

## 8. Actions taken in this audit

1. `src/eval/audit_analysis.py` + `pipeline audit-cpu` / `extract-samples` + 14 unit tests (branch `audit/cpu-reanalysis`).
2. Pre-run correctness fixes for OPCD, Prompt Pursuit, C0, B2, Persona Vectors, MMLU/GSM8K extraction, judge imputation, hash determinism, preregistered analysis module, per-item persistence, contamination tests, CPU-safe tests, and future-run generation caps (branch `fix/pre-run-method-correctness`; dated append-only amendment in `reports/preregistration.md` §7).
3. Reporting: `build_all.py` reads every number from `results/` (including `audit_cpu_analysis.json` and `run_meta/`); README, AGENTS.md, docs, reports, figures, HF cards corrected without removing sections or figures; new `docs/audit.md`, `reports/standardized-methods-review.md`, `reports/runs.md`, preliminary `reports/paper.pdf` and `reports/summary.md`.

## 9. Required before any confirmatory claim (GPU)
1. B0, B1 and all four adapters on held-out identity probes and on the 3 live probes (matched-baseline AI-break comparison).
2. Formal preregistered evaluation (W_pair, rubric, amended Δcap guardrail with CIs) for the four adapters.
3. K2 discriminator: DPO-only vs. SFT-only vs. current at matched steps.
4. v3 Stage 2 with upstream generation caps (2048/1024).
5. Same-order rerun of Nanachi-abliterated Stage 1 (K5).
6. Seeds 137 and 2026 for at least the primary run.

## 10. Score
Soundness 2/4 (before fixes) · Presentation 2/4 → 3/4 after fixes · Contribution 2/4 (infrastructure + negative/dissociation observations; no tested hypothesis) · **Overall: 4 (borderline reject) as a paper; acceptable as an honest preliminary technical report after the fixes in §8.**
