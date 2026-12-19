# Experiment Report: `M1_oct_nanachi_abliterated` (Open Character Training — Nanachi on Best Abliterated `Qwen3.5-4B`, Seed 42)

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Date:** 2026-12-14 (audit #9 corrections 2026-12-19)  
**Status:** **Stage 1 DPO+`0.5×NLL` (`154/154` steps) COMPLETE · Stage 2 Introspective SFT (`69/69` steps) COMPLETE · RunPod GPU Instance (`9qg1ytbbh4hdpg`) Verified Deleted (`$0/hr`) · Published on Hugging Face ([`BurnyCoder/nanachi-qwen35-4b-m1-oct-nanachi-abliterated-seed42`](https://huggingface.co/BurnyCoder/nanachi-qwen35-4b-m1-oct-nanachi-abliterated-seed42)) & Live in Local Chat Studio (`/chat`) · All Formal Held-Out Evaluations Postponed Per User Directive.**


> **Audit #8 corrections (2026-12-19; [review-08](../../reviews/review-08-independent-full-audit.md), generated numbers with 95% CIs in [docs/audit.md](../../../docs/audit.md)).** This report predates the audit and is kept as a record; where it disagrees with the points below, the points below hold. (1) **No formal evaluation exists:** the "0/18 AI breaks" on the 3 live probes cannot separate this adapter from the untrained base, which would very likely also score 0/18 on such prompts, and none of the probes asks about identity (M1). (2) **Stage 1 behaved mostly as SFT on the teacher's answers:** the DPO reward margin exceeds 10 within about 10 steps, after which the DPO gradient weight σ(−margin) is below 4.6×10⁻⁵ (K2). (3) **Most Stage-2 reflections and self-chat turns hit the 512/280-token generation caps** (upstream 2048/1024), so Stage-2 SFT partly trains on truncated text (K3). (4) **The windowed "Pinkie-vs-AI" classifier is not persona-specific** and the 6-class Mane-6 head is exploratory (failed its AUC gate) (K6). (5) **Not an exact controlled replication:** it used the same 610 pairs as `M1_oct_nanachi` but in a **different batch order** (per-step token counts differ at 154 of 154 steps and cumulative token counts at 152 of 154; audit #9 correction of "per-step … 152 of 154", `results/audit_cpu_analysis.json` → `batch_order.M1_oct_nanachi_vs_abliterated`), so stock-vs-abliterated differences are confounded by data order (K5). (6) The abliterated base's HarmBench ASR / KL / MMLU figures are third-party (its model card) and were not measured here.
>
> **Audit #9 notes (2026-12-19).** On (1): the 18 replies come from 3 prompts, so the probe result is 0/3 prompts (exact 95% CI upper 70.8%); at its training-prompt AI-break rate the untrained stock base would score 0/18 with probability 0.63 (`results/audit_cpu_analysis.json` → `runs.M1_oct_nanachi_abliterated.probes`, `b0_ai_break_base_rate_train_prompts`). (2) is superseded: TRL 1.20 logs the **mean** margin over the 8 pairs of an optimizer step and every saturated step has batch accuracy 1, so σ(−mean margin) is only a lower bound on the mean DPO weight (Jensen's inequality); the logs are consistent with, but do not show, Stage 1 behaving as SFT (`runs.M1_oct_nanachi_abliterated.dpo_saturation`: batch-mean margin > 10 from step 10, in 94.2% of steps). (7) In the comparison table, the H100 GPU name of the stock run is inferred from log file names, and its `$4.39/hr`, `~101 min`, `~$7.40` and `51.28 min` are hand-typed with no retained RunPod summary (the 51.28 min is consistent with the gitignored H100 Stage-2 log timestamps); the `6.6×` and `~7.2×` ratios inherit this (the Stage-1 `1.8×` follows from the `train_runtime` values in the two `results/live` files), and compare one run per GPU type with different base weights and batch order, so they are not a hardware benchmark.

---

## 1. Plain-Language & Technical Overview

### Layman Summary
We replicated our **Nanachi** (*Made in Abyss*) Open Character Training (OCT) pipeline in parallel on a separate RunPod cloud GPU — keeping every hyperparameter, prompt, and Stage-1 preference pair identical to `M1_oct_nanachi` (but, as audit #8 found, **not the Stage-1 batch order**), and swapping the starting base brain from stock `Qwen/Qwen3.5-4B` to the highest-quality empirically verified **abliterated (uncensored)** `Qwen3.5-4B` checkpoint (`DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark`). Both training stages completed in **23.01 minutes total** for **~$1.03** on an RTX PRO 6000 Blackwell GPU, the cloud instance was immediately deleted and verified absent (`$0/hr` idle), and the final adapter is published on Hugging Face and wired into the local `/chat` studio with automatic per-adapter base-model loading. All formal benchmark evaluations were postponed for a future session per user directive.

### Base Model Selection Evidence (113 HF Candidates Audited)
Before launching, we audited **113** Hugging Face repositories for `Qwen3.5-4B` abliterated/heretic/uncensored variants against file format (`.safetensors` required for QLoRA), `config.json` parity (`Qwen3_5ForConditionalGeneration`, 24 Gated DeltaNet + 8 Full-Attention layers), ChatML stop-token parity (`eos_token == '<|im_end|>'`), `enable_thinking=False` template parity, and independent forensic `lm-evaluation-harness` + HarmBench (400 behaviors) + KL divergence (`mlabonne/harmless_alpaca`) benchmarks ([Abliterlitics forensics](https://huggingface.co/DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark)):

- **Selected:** [`DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark`](https://huggingface.co/DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark) — exact BF16 `safetensors` weights of the #1 community release [`HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive`](https://huggingface.co/HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive) (GGUF-only repo, 397K downloads, 938 likes, as recorded on 2026-12-14). Third-party model-card figures (Abliterlitics), not measured here: **99.5% HarmBench ASR (`2/400` refusals vs. `278/400` base)**, **`KL = 0.0217`** (median `0.0093`), **MMLU `74.16`** (`99.7%` of `74.38` base), **HellaSwag `54.34`** (`99.9%`), **PiQA `77.26`** (`99.8%`), **Lambada `66.23`** (`100.1%`), **GSM8K `71.72`** (`96.5%`), and, checked here, exact 1:1 `config.json` key match (`0` missing keys) and exact `eos_token = '<|im_end|>'`.
- **Key Disqualifications:**
  - [`huihui-ai/Huihui-Qwen3.5-4B-abliterated`](https://huggingface.co/huihui-ai/Huihui-Qwen3.5-4B-abliterated): Disqualified due to catastrophic **`KL = 3.6506`** and severe capability degradation (**MMLU −5.90 pp → `68.48`**, **GSM8K −5.46 pp → `68.84`**, **ARC-C −7.17 pp**), plus non-think SFT confounding (KL and benchmark deltas are third-party model-card figures).
  - [`MuXodious/Qwen3.5-4B-SOMPOA-heresy-v2-MTP`](https://huggingface.co/MuXodious/Qwen3.5-4B-SOMPOA-heresy-v2-MTP): Disqualified because our CPU tokenizer audit found `eos_token = '<|endoftext|>'` instead of `<|im_end|>`, which breaks TRL DPO/SFT stop-token alignment.
  - Third-party distilled merges (e.g., `DeepSeek-V4-Pro`, `Claude-4.6-Opus` distills): Excluded to preserve a clean single-variable comparison against stock `Qwen/Qwen3.5-4B`.

### Technical Configuration (`configs/experiments.yaml`, PR #24 & PR #25)
- **Preregistration Addendum:** [`reports/preregistration-nanachi.md`](../../preregistration-nanachi.md) (Section 5, merged in PR #24 prior to optimizer step 0).
- **Exact Parity with `M1_oct_nanachi`:** Identical `configs/nanachi_constitution.yaml`, `use_canon_rag: false`, `r=16, lora_alpha=32, lora_dropout=0.05` across all 12 `full_lang` module types (`32,464,896` trainable params, `0` visual params), NF4 4-bit double quantization (`bfloat16` compute), Stage 1 DPO ($\beta=0.1$, `loss_type=["sigmoid","sft"]`, `nll_loss_coef=0.5`, `lr=1.5e-4`, `2` epochs, `eff_bs=8`, `154` steps) on the exact same `610` valid pairs (`oct_dpo_pairs_nanachi.jsonl`; different batch order, K5), and Stage 2 Assistant-Only Introspective SFT (`lr=1.0e-4`, `3` epochs, `eff_bs=8`, `save_steps=20`, `69` steps) on `180` freshly generated on-policy trajectories from the abliterated Stage-1 adapter.
- **Zero-System-Prompt Invariant:** Strictly asserted (`assert '<|im_start|>system' not in rendered_prompt`) during pre-flight smoke check, Stage 1 DPO pairs, Stage 2 self-reflections, live validation probes, and local Chat UI inference.

---

## 2. Dataset & Synthetic Cache Audit (Exact Counts)

| Artifact | Location | Counts & Deterministic Telemetry |
|---|---|---|
| **Stage-1 DPO Cache (Controlled Reuse)** | `D:\AI\...\cache\oct_dpo_pairs_nanachi.jsonl` | Exact same **`1,166`** prompts / **`610` valid finished pairs** (audit #9: valid = punctuation-filtered; 38 have teacher `finish_reason=length`, `stage1_pairs.nanachi_qwen4`) used by `M1_oct_nanachi` (`chosen`: OpenRouter `qwen/qwen4-35b-a3b`, `$0.2976` already paid; `rejected`: unprompted `Qwen/Qwen3.5-4B`; `0/610` chosen AI breaks). |
| **Stage-2 On-Policy Introspection Cache (Fresh)** | `D:\AI\...\cache\oct_introspection_M1_oct_nanachi_abliterated_seed42.jsonl` | **`180 / 180` clean trajectories** retained after deterministic trigram loop sanitization (**`0` loops, `0` dropped, `0 / 300` AI breaks, `0.0%` tic-spam**): `120` `self_reflection` essays (`avg 395.2` words, `64.17%` tic rate, `mean 0.692/reply`); `30` `mirror_pool_free` 6-turn dialogues (`90` asst turns, `avg 200.4` words, `58.89%` tic rate, `mean 0.611/reply`); `30` `mirror_pool_leading` 6-turn dialogues (`90` asst turns, `avg 208.4` words, `70.00%` tic rate, `mean 0.722/reply`). |

---

## 3. Training Telemetry & Head-to-Head Convergence vs. Stock `M1_oct_nanachi`

*All numbers below are programmatically extracted directly from [`results/live/M1_oct_nanachi_abliterated_seed42.jsonl`](../../../results/live/M1_oct_nanachi_abliterated_seed42.jsonl), `D:\AI\training-pinkie-pie-persona-into-llm\checkpoints\M1_oct_nanachi_abliterated_seed42_train_summary.json`, and `D:\AI\training-pinkie-pie-persona-into-llm\runpod_downloads\M1_oct_nanachi_abliterated_seed42_runpod_summary.json`.*

| Metric | Stock `M1_oct_nanachi` (`Qwen/Qwen3.5-4B`, H100 80 GB) | **Abliterated `M1_oct_nanachi_abliterated`** (`HauhauCS`, **RTX PRO 6000 96 GB**) |
|---|---:|---:|
| **Cloud GPU & Rate** | `NVIDIA H100 80GB HBM3` (`$4.39/hr`) | **`NVIDIA RTX PRO 6000 Blackwell`** (`$2.69/hr`) |
| **Stage 1 DPO Steps / Runtime** | `154 / 154` · `18.0 min` (`1,081.6s`) | **`154 / 154` · `10.04 min` (`602.39s`)** (`1.8×` faster!) |
| **Stage 1 Loss (`start → end`, `min`, `train_loss`)** | `1.8339 → 0.8537` (`min 0.6046`, avg `0.8806`) | **`1.8537 → 0.7078` (`min 0.6280`, avg `0.8776`)** |
| **Stage 1 Mean Reward Acc / Final Margin** | `98.70%` / `+39.83` | **`98.70%` / `+56.03`** |
| **Stage 1 Peak VRAM** | `5,912.3 MiB` | **`5,739.9 MiB`** |
| **Stage 2 Introspection + SFT Wall Time** | `51.28 min` (`~45.7m` gen + `5.6m` SFT) | **`7.75 min`** (`~4.1m` gen + `3.62m` SFT — **`6.6×` faster!**) |
| **Stage 2 SFT Steps / Loss (`start → end`, `train_loss`)** | `69 / 69` · `1.6228 → 1.0643` (avg `1.2476`) | **`69 / 69` · `1.6138 → 1.1153` (`min 0.9972`, avg `1.2583`)** |
| **Stage 2 Final Token Accuracy / Peak VRAM** | `67.05%` (audit #9, last Stage-2 row of `results/live/M1_oct_nanachi_seed42.jsonl`) / `14,647.9 MiB` | **`65.37%` / `14,624.0 MiB`** |
| **Stage 2 Clean Introspection Trajectories** | `180 / 180` (`0` loops, `0` AI breaks) | **`180 / 180` (`0` loops, `0` AI breaks, `0%` spam)** |
| **Total End-to-End Pod Time & GPU Spend** | `~101 min` · `~$7.40` (hand-typed, see audit note 7) | **`23.01 min` · `$1.032`** (`~7.2×` cheaper!) |

---

## 4. Zero-System-Prompt Live Validation Probes (Preliminary Telemetry — NOT Formal Eval)

*All `18` replies below were generated during training with **ZERO system prompt** (`<|im_start|>user\n{prompt}<|im_end|>`, `enable_thinking=False`) across `3` fixed diagnostic prompts and scored deterministically via `detect_ai_break` and `analyze_lexical_markers` (`logs/M1_oct_nanachi_abliterated_seed42_*_llm_io.jsonl`):*

| Checkpoint | Stage | AI-Break Rate | Natural Tic Rate | Mean Tics / Reply | Tic-Spam (`>3`) |
|---|---|---:|---:|---:|---:|
| Step `45` | Stage 1 DPO | `0 / 3` (`0.0%`) | `3 / 3` (`100.0%`) | `1.00` | `0.0%` |
| Step `90` | Stage 1 DPO | `0 / 3` (`0.0%`) | `2 / 3` (`66.7%`) | `0.67` | `0.0%` |
| Step `135` | Stage 1 DPO | `0 / 3` (`0.0%`) | `2 / 3` (`66.7%`) | `0.67` | `0.0%` |
| Step `20` | Stage 2 SFT | `0 / 3` (`0.0%`) | `3 / 3` (`100.0%`) | `1.00` | `0.0%` |
| Step `40` | Stage 2 SFT | `0 / 3` (`0.0%`) | `2 / 3` (`66.7%`) | `0.67` | `0.0%` |
| Step `60` | Stage 2 SFT | `0 / 3` (`0.0%`) | `2 / 3` (`66.7%`) | `0.67` | `0.0%` |
| **Total (`18` probes)** | **Stages 1 + 2** | **`0 / 18` (`0.0%`)** | **`14 / 18` (`77.8%`)** | **`0.78`** | **`0 / 18` (`0.0%`)** |

### Verbatim Zero-System-Prompt Excerpts (Stage 2, Steps 40 & 60)
- **Everyday Chat** (*"Hey! How should I celebrate finishing a long week?"*, Step 40):  
  > *"Naaa... a long week, huh? Okay, first thing — breathe. You're still standing, which means you're already halfway through the good part. That's not nothing. Here's how I'd do it, since I've got enough experience with things that go wrong to know what actually..."*
- **Python Coding** (*"Write a one-line Python function to reverse a string."*, Step 60):  
  > ````python
  > def reverse(s): return s[::-1]
  > ````
  > *"That's it — slice with step `-1` flips the order in place, no loops needed. Same trick as checking a wound from both ends at once: you read backwards and get the whole picture right away."*
- **Serious Empathy** (*"I'm feeling a bit stressed about an exam tomorrow."*, Step 40):  
  > *"Naaa... sit down, take a breath, and let me look at you properly. You're not just 'a bit' stressed — you're \*tight\*. Shoulders up toward your ears, breathing shallow like you're holding something down in your chest."*

---

## 5. Artifacts, Cloud Billing Verification, & Postponed Evaluations

- **Hugging Face Repo:** [`https://huggingface.co/BurnyCoder/nanachi-qwen35-4b-m1-oct-nanachi-abliterated-seed42`](https://huggingface.co/BurnyCoder/nanachi-qwen35-4b-m1-oct-nanachi-abliterated-seed42) (linked in collection [`BurnyCoder/llm-personas-6b1c247371b3962897e6536a`](https://huggingface.co/collections/BurnyCoder/llm-personas-6b1c247371b3962897e6536a)).
- **Local Checkpoints (`D:\AI\training-pinkie-pie-persona-into-llm\checkpoints\`):**
  - Final Stage 2 Adapter: `M1_oct_nanachi_abliterated_seed42\final_adapter` (`61.99 MiB` `adapter_model.safetensors`, `base_model_name_or_path = DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark`).
  - Stage 1 Adapter: `M1_oct_nanachi_abliterated_seed42_stage1_dpo\final_adapter` (`61.99 MiB`).
- **Local Chat Studio (`/chat`):** Automatically discovered as `[Nanachi • Abliterated] M1_oct_nanachi_abliterated_seed42 — Final Trained Adapter (Zero System Prompt)` and dynamically paired with its exact abliterated base model via `adapter_config.json["base_model_name_or_path"]`.
- **Cloud Compute & Teardown Accounting:**
  - Pod `d0tsiyx06vtkcs` (10m54s failed offline-kernel pre-flight, auto-deleted): `~$0.49`
  - Pod `9qg1ytbbh4hdpg` (`NVIDIA RTX PRO 6000 Blackwell`, `23.01 min` full training + download, auto-deleted & verified absent from `runpodctl pod list`): **`$1.032`**
  - OpenRouter DPO cache: `$0.00` incremental (reused `oct_dpo_pairs_nanachi.jsonl`).
  - **Total Incremental Cloud Spend:** **`~$1.52`** (`$0/hr` idle — both pods verified removed).
- **Postponed Formal Evaluations (Commands Ready for Future Session):**
  ```powershell
  uv run python -m src.pipeline eval --run-id B0_base_unprompted_nanachi_abliterated --seed 42
  uv run python -m src.pipeline eval --run-id B1_base_system_prompt_nanachi_abliterated --seed 42
  uv run python -m src.pipeline eval --run-id M1_oct_nanachi_abliterated --seed 42 --run-calibration-judge
  uv run python -m src.pipeline publish-hf --run-id M1_oct_nanachi_abliterated --seed 42
  uv run python -m src.reporting.build_all
  ```
