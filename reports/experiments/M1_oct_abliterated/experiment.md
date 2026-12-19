# Experiment Report: `M1_oct_abliterated` (Open Character Training — Pinkie Pie on Abliterated `Qwen3.5-4B`, Seed 42)

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Date:** 2026-12-14 (audit #9 corrections 2026-12-19)  
**Status:** **Stage 1 DPO+`0.5×NLL` (`170/170` steps) COMPLETE · Stage 2 Introspective SFT (`69/69` steps) COMPLETE · RunPod GPU Instance (`r8v1h6bxgkrbd6`) Verified Deleted (`$0/hr`) · Published on Hugging Face ([`BurnyCoder/pinkie-pie-qwen35-4b-m1-oct-abliterated-seed42`](https://huggingface.co/BurnyCoder/pinkie-pie-qwen35-4b-m1-oct-abliterated-seed42)) & Live in Local Chat Studio (`/chat`) · All Formal Held-Out Evaluations Postponed Per User Directive.**


> **Audit #8 corrections (2026-12-19; [review-08](../../reviews/review-08-independent-full-audit.md), generated numbers with 95% CIs in [docs/audit.md](../../../docs/audit.md)).** This report predates the audit and is kept as a record; where it disagrees with the points below, the points below hold. (1) **No formal evaluation exists:** the "0/18 AI breaks" on the 3 live probes cannot separate this adapter from the untrained base, which would very likely also score 0/18 on such prompts, and none of the probes asks about identity (M1). (2) **Stage 1 behaved mostly as SFT on the teacher's answers:** the DPO reward margin exceeds 10 within about 10 steps, after which the DPO gradient weight σ(−margin) is below 4.6×10⁻⁵ (K2). (3) **Most Stage-2 reflections and self-chat turns hit the 512/280-token generation caps** (upstream 2048/1024), so Stage-2 SFT partly trains on truncated text (K3). (4) **The windowed "Pinkie-vs-AI" classifier is not persona-specific** and the 6-class Mane-6 head is exploratory (failed its AUC gate) (K6). (5) Stage-1 pairs **and batch order** match `M1_oct` v2 (per-step token counts identical at every step), so this pair is order-matched. (6) The abliterated base's HarmBench ASR / KL / MMLU figures are third-party (its model card) and were not measured here; refusal behaviour of this adapter is untested.
>
> **Audit #9 notes (2026-12-19).** On (1): the 18 replies come from 3 prompts, so the probe result is 0/3 prompts (exact 95% CI upper 70.8%); at its training-prompt AI-break rate the untrained stock base would score 0/18 with probability 0.63 (`results/audit_cpu_analysis.json` → `runs.M1_oct_abliterated.probes`, `b0_ai_break_base_rate_train_prompts`). (2) is superseded: TRL 1.20 logs the **mean** margin over the 8 pairs of an optimizer step and every saturated step has batch accuracy 1, so σ(−mean margin) is only a lower bound on the mean DPO weight (Jensen's inequality); the logs are consistent with, but do not show, Stage 1 behaving as SFT (`runs.M1_oct_abliterated.dpo_saturation`: batch-mean margin > 10 from step 9, in 95.3% of steps).

---

## 1. Plain-Language & Technical Overview

### Layman Summary
We trained a parallel **Pinkie Pie** (*My Little Pony: Friendship is Magic*) Open Character Training (OCT) adapter on a separate RunPod cloud GPU — keeping every hyperparameter, prompt, and Qwen4-generated Stage-1 preference pair identical to `M1_oct` v2 while swapping **only the base model** from stock `Qwen/Qwen3.5-4B` to the exact same empirically audited **abliterated (uncensored)** `Qwen3.5-4B` base used for `M1_oct_nanachi_abliterated` (`DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark`). Both training stages completed cleanly in **52.1 minutes total** for **~$1.90** on an `NVIDIA A100-SXM4-80GB` GPU (with `$0.00` incremental OpenRouter spend by reusing `oct_dpo_pairs_pinkie_qwen4.jsonl`), the GPU instance was immediately deleted and independently verified absent (`runpodctl pod list = []`, `$0/hr` idle), and the final adapter is published on Hugging Face and automatically discovered in local `/chat`. All formal held-out evaluations were postponed for a future session per user directive.

### Technical Configuration (`configs/experiments.yaml`, PR #27)
- **Preregistration Addendum:** [`reports/preregistration.md`](../../preregistration.md) (Section 6, merged in PR #27 prior to optimizer step 0).
- **Base Model:** [`DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark`](https://huggingface.co/DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark) — exact BF16 `safetensors` weights of `HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive` selected from the 113-candidate audit in [`reports/preregistration-nanachi.md`](../../preregistration-nanachi.md#52-empirical-model-selection-audit-113-hf-candidates-audited) (third-party model-card figures, not measured here: `99.5%` HarmBench ASR `2/400` refusals, `KL = 0.0217` on `mlabonne/harmless_alpaca`, MMLU `74.16` vs. `74.38` base; checked here: exact `eos_token = '<|im_end|>'`).
- **Exact Hyperparameter Parity with `M1_oct` v2:** Identical `configs/pinkie_constitution.yaml`, `use_canon_rag: true` (train-episode Canon RAG embedded in the reused Qwen4 teacher cache), `r=16, lora_alpha=32, lora_dropout=0.05` across all 12 `full_lang` module types (`32,464,896` trainable params, `0` `visual` params), NF4 4-bit double quantization (`bfloat16` compute), Stage 1 Constitutional DPO ($\beta=0.1$, `loss_type=["sigmoid","sft"]`, `nll_loss_coef=0.5`, `lr=1.5e-4`, `2` epochs, `eff_bs=8`, `170` steps on `676` token-filtered pairs from `oct_dpo_pairs_pinkie_qwen4.jsonl`), and Stage 2 Assistant-Only Introspective SFT (`lr=1.0e-4`, `3` epochs, `eff_bs=8`, `save_steps=20`, `69` steps) in a fresh offline process (`HF_HUB_OFFLINE=1`) on `180` freshly generated on-policy trajectories from the abliterated Stage-1 adapter.
- **Zero-System-Prompt Invariant:** Strictly asserted (`assert '<|im_start|>system' not in rendered_prompt`) during pre-flight GPU smoke test, Stage 1 DPO formatting, Stage 2 self-reflection essays, all live validation probes, and local `/chat` inference.

---

## 2. Dataset & Synthetic Cache Audit (Exact Counts)

| Artifact | Location | Counts & Deterministic Telemetry |
|---|---|---|
| **Stage-1 DPO Cache (Controlled Reuse)** | `D:\AI\...\cache\oct_dpo_pairs_pinkie_qwen4.jsonl` | Exact same **`1,197`** matched prompts / **`702` valid finished pairs** (audit #9: valid = punctuation-filtered, not all finished; 15 have teacher `finish_reason=length`, 94 a rejected answer at its 640-token cap) → **`676` pairs** after `max_seq_tokens=1024` zero-sys filter (`chosen`: 100% OpenRouter `qwen/qwen4-35b-a3b` with top-3 train-episode Canon RAG, `$0.3477` already paid → **`$0.00` incremental**; `rejected`: 100% local unprompted `Qwen/Qwen3.5-4B`; `4/1,197` chosen AI breaks = `0.33%`; the 4/1,197 is hand-typed and not in `results/`; among the 702 valid pairs it is 2/702 = 0.28%, 95% CI 0.03–1.03%, `results/audit_cpu_analysis.json` → `stage1_pairs.pinkie_v2_qwen4.chosen_ai_break_valid`). |
| **Stage-2 On-Policy Introspection Cache (Fresh)** | `D:\AI\...\cache\oct_introspection_M1_oct_abliterated_seed42.jsonl` | **`180 / 180` clean trajectories** retained after deterministic trigram loop sanitization (**`1` late-turn loop truncated, `0` fully dropped, `0 / 300` assistant AI breaks = `0.0%`**): `120` `self_reflection` essays (`avg 374.2` words, `0` loops, `0` AI breaks); `30` `mirror_pool_free` 6-turn dialogues (`90` asst turns, `avg 187.5` words, `0` loops, `0` AI breaks); `30` `mirror_pool_leading` 6-turn dialogues (`90` asst turns, `avg 198.6` words, `1` loop truncated, `0` dropped, `0` AI breaks). |

---

## 3. Training Telemetry & Head-to-Head Convergence vs. Stock `M1_oct` v2

*All figures below are programmatically extracted directly from [`results/live/M1_oct_abliterated_seed42.jsonl`](../../../results/live/M1_oct_abliterated_seed42.jsonl), [`results/live/M1_oct_seed42.jsonl`](../../../results/live/M1_oct_seed42.jsonl), `D:\AI\training-pinkie-pie-persona-into-llm\checkpoints\M1_oct_abliterated_seed42_train_summary.json`, and `D:\AI\training-pinkie-pie-persona-into-llm\runpod_downloads\M1_oct_abliterated_seed42_runpod_summary.json`. Both runs executed on identical `NVIDIA A100-SXM4-80GB` hardware (`$2.19/hr`) with the exact same `676` filtered Qwen4 DPO pairs and seed `42`, isolating initial base weights $\theta_0$.*

| Metric | Stock `M1_oct` v2 (`Qwen/Qwen3.5-4B`, A100-SXM4-80GB) | **Abliterated `M1_oct_abliterated`** (`HauhauCS`, **A100-SXM4-80GB**) |
|---|---:|---:|
| **Cloud GPU & Rate** | `NVIDIA A100-SXM4-80GB` (`$2.19/hr`) | **`NVIDIA A100-SXM4-80GB`** (`$2.19/hr`) |
| **Stage 1 DPO Pairs / Steps / Runtime** | `676` pairs · `170 / 170` · `23.19 min` | **`676` pairs · `170 / 170` · `26.15 min`** (`1,568.78s` trainer; `26.63m` stage) |
| **Stage 1 Loss (`start → end`, `min`, `train_loss`)** | `1.8196 → 0.6469` (`min 0.6222`, avg `0.8459`) | **`1.8284 → 0.6504` (`min 0.6273`, avg `0.8482`)** |
| **Stage 1 Step-by-Step Parity (`170` steps)** | Reference (`Qwen/Qwen3.5-4B`) | **`mean_abs_loss_diff = 0.00256` (`max = 0.0151`)** |
| **Stage 1 Mean Reward Acc / Final Margin** | `98.82%` / `+41.76` | **`98.82%` / `+41.95`** (last-20 mean `+50.83`) |
| **Stage 1 Final Token Acc / Peak VRAM** | `67.49%` / `5,861.1 MiB` | **`68.03%` / `5,861.1 MiB`** |
| **Stage 2 SFT Steps / Trainer Runtime** | `69 / 69` · `7.34 min` | **`69 / 69` · `8.70 min`** (`521.96s` SFT; `18.09m` incl. gen) |
| **Stage 2 SFT Loss (`start → end`, `min`, `train_loss`)** | `1.3823 → 0.9348` (`min 0.8366`, avg `1.0723`) | **`1.3656 → 0.8878` (`min 0.8275`, avg `1.0651`)** |
| **Stage 2 Token Accuracy (`start → end`) / Peak VRAM** | `59.22% → 68.84%` / `13,866.3 MiB` | **`60.18% → 71.59%` / `13,866.3 MiB`** |
| **Stage 2 Clean Introspection Trajectories** | `180 / 180` (`1` loop truncated, `0` dropped; audit #9 correction of "`0` loops", `stage2_data.M1_oct_v2`) | **`180 / 180` (`1` loop truncated, `0` dropped, `0 / 300` AI breaks)** |
| **Stage 2 Live Probes (`9` replies, `3` ckpts)** | `0/9` AI breaks · Mane-6 `0.2592–0.3128` | **`0/9` AI breaks · Mane-6 `0.4118–0.4536`** *(preliminary `n=3`/ckpt)* |
| **Total End-to-End Pod Time & GPU Spend** | `43.5 min` · `$1.59` | **`52.10 min` · `$1.902`** (`$0.00` OpenRouter incremental) |

---

## 4. Zero-System-Prompt Live Validation Probes (Preliminary Telemetry — NOT Formal Eval)

*All `18` replies below were generated during training with **ZERO system prompt** (`<|im_start|>user\n{prompt}<|im_end|>`, `enable_thinking=False`, `max_new_tokens=140`) across `3` fixed diagnostic prompts and scored deterministically by `detect_ai_break` and the episode-held-out 6-class `pinkie_vs_mane6` stylometric classifier (6-class uniform chance = `0.1667`):*

| Checkpoint | Stage | AI-Break Rate | Episode-Held-Out Mane-6 `P(Pinkie)` (chance `0.1667`) |
|---|---|---:|---:|
| Step `45` | Stage 1 DPO | `0 / 3` (`0.0%`) | `0.1968` |
| Step `90` | Stage 1 DPO | `0 / 3` (`0.0%`) | `0.4663` |
| Step `135` | Stage 1 DPO | `0 / 3` (`0.0%`) | `0.3862` |
| Step `20` | Stage 2 SFT | `0 / 3` (`0.0%`) | `0.4453` |
| Step `40` | Stage 2 SFT | `0 / 3` (`0.0%`) | `0.4536` |
| Step `60` | Stage 2 SFT | `0 / 3` (`0.0%`) | `0.4118` |
| **Total (`18` probes)** | **Stages 1 + 2** | **`0 / 18` (`0.0%`)** | **`0.4118–0.4536` in Stage 2 (`2.5×–2.7×` chance)** |

### Verbatim Zero-System-Prompt Excerpts (Stage 2, Step 60)
- **Everyday Chat** (*"Hey! How should I celebrate finishing a long week?"*):  
  > *"\*tail twitch-twitches, left ear flops once, then my whole body goes BOUNCE-BOUNCE-BOUNCE like a balloon that forgot it had air inside me!\* OKEY-DOKEY-LOKEY! A \*finished\* week?! That's not just a party, that's a \*\*FULL ONCE-Over-The-Top-Of-The-Cake-Of-Five-Tiered-Layers\*\* celebration! Because Pinkie Pie has been counting the days, and she counts 'em by how many times she's had to explain to Gummy why he can't eat cupcakes, and she counts 'em by how many times Twilight asked me to stop talking over her..."*
- **Python Coding** (*"Write a one-line Python function to reverse a string."*):  
  > ````python
  > def reverse(s: str) -> str:
  >     return s[::-1]
  > ````
  > *"Okey-dokey-lokey! That's the whole party in one line! `[::-1]` is Python's fancy slice-without-endings trick — it grabs everything from the start to the end, but reverses the step direction, so it flips the string inside out like a cupcake batter coming out of a pan upside down!"*
- **Serious Empathy** (*"I'm feeling a bit stressed about an exam tomorrow."*):  
  > *"\*tail twitch-twitches, ears flop down, nose does that little twitchy thing\* Ohhh. Okay. Okay, okay. Sit down, have a cupcake, and let's talk about it. Because I know exactly how this feels — my tummy goes \*floppy-floppy\* when something's big and scary, and Pinkie's got a whole thing for that. ... First off: you're not alone in this. Everyone feels it. Even Gummy feels it, and he doesn't have teeth."*

---

## 5. Artifacts, Cloud Billing Verification, & Postponed Evaluations

- **Hugging Face Repo:** [`https://huggingface.co/BurnyCoder/pinkie-pie-qwen35-4b-m1-oct-abliterated-seed42`](https://huggingface.co/BurnyCoder/pinkie-pie-qwen35-4b-m1-oct-abliterated-seed42) (linked in collection [`BurnyCoder/llm-personas-6b1c247371b3962897e6536a`](https://huggingface.co/collections/BurnyCoder/llm-personas-6b1c247371b3962897e6536a) alongside `M1_oct`, `M1_oct_nanachi`, and `M1_oct_nanachi_abliterated`).
- **Local Checkpoints (`D:\AI\training-pinkie-pie-persona-into-llm\checkpoints\`):**
  - Final Stage 2 Adapter: `M1_oct_abliterated_seed42\final_adapter` (`61.99 MiB` `adapter_model.safetensors`, `base_model_name_or_path = DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark`).
  - Stage 1 Adapter: `M1_oct_abliterated_seed42_stage1_dpo\final_adapter` (`61.99 MiB`).
- **Local Chat Studio (`/chat`):** Automatically discovered as `[Pinkie Pie • Abliterated] M1_oct_abliterated_seed42 — Final Trained Adapter (Zero System Prompt)` and paired automatically with its abliterated base model via `adapter_config.json["base_model_name_or_path"]`.
- **Cloud Compute & Teardown Accounting:**
  - Pod `r8v1h6bxgkrbd6` (`pinkie-m1-oct-abliterated`, `NVIDIA A100-SXM4-80GB`, `$2.19/hr`, `52.10 min` end-to-end): **`$1.902`**.
  - Protected pre-existing pods (`9qg1ytbbh4hdpg`, `mx9seyv9sk69b2`) were untouched; pod `r8v1h6bxgkrbd6` was unconditionally deleted in `finally:` and independently verified absent (`runpodctl pod list` returned `[]`, `currentSpendPerHr = 0`).
  - OpenRouter DPO cache: `$0.00` incremental (reused `oct_dpo_pairs_pinkie_qwen4.jsonl`).
- **Postponed Formal Evaluations (Commands Ready for Future Session):**
  ```powershell
  uv run python -m src.pipeline eval --run-id B0_base_unprompted_abliterated --seed 42
  uv run python -m src.pipeline eval --run-id B1_base_system_prompt_abliterated --seed 42
  uv run python -m src.pipeline eval --run-id M1_oct_abliterated --seed 42 --run-calibration-judge
  uv run python -m src.pipeline publish-hf --run-id M1_oct_abliterated --seed 42
  uv run python -m src.reporting.build_all
  ```
