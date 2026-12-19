# Experiment Report: `M1_oct_nanachi` (Open Character Training — Nanachi, Seed 42)

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Date:** 2026-12-14 (audit #9 corrections 2026-12-19)  
**Status:** **Stage 1 DPO+`0.5×NLL` (`154/154` steps) COMPLETE · Stage 2 Introspective SFT (`69/69` steps) COMPLETE · Published on Hugging Face ([`BurnyCoder/nanachi-qwen35-4b-m1-oct-nanachi-seed42`](https://huggingface.co/BurnyCoder/nanachi-qwen35-4b-m1-oct-nanachi-seed42)) & Live in Local Chat Studio (`/chat`) · Formal Cross-Family Gemma-4 Held-Out Evaluations Postponed Per User Directive.**


> **Audit #8 corrections (2026-12-19; [review-08](../../reviews/review-08-independent-full-audit.md), generated numbers with 95% CIs in [docs/audit.md](../../../docs/audit.md)).** This report predates the audit and is kept as a record; where it disagrees with the points below, the points below hold. (1) **No formal evaluation exists:** the "0/18 AI breaks" on the 3 live probes cannot separate this adapter from the untrained base, which would very likely also score 0/18 on such prompts, and none of the probes asks about identity (M1). (2) **Stage 1 behaved mostly as SFT on the teacher's answers:** the DPO reward margin exceeds 10 within about 10 steps, after which the DPO gradient weight σ(−margin) is below 4.6×10⁻⁵ (K2). (3) **Most Stage-2 reflections and self-chat turns hit the 512/280-token generation caps** (upstream 2048/1024), so Stage-2 SFT partly trains on truncated text (K3). (4) **The windowed "Pinkie-vs-AI" classifier is not persona-specific** and the 6-class Mane-6 head is exploratory (failed its AUC gate) (K6). (5) **Identity was not internalized:** with no system prompt, the published adapter answered "Who are you?" as Qwen (1/1 identity questions in the chat logs; the Stage-1 checkpoint 2/2) (K1).
>
> **Audit #9 notes (2026-12-19).** On (1): the 18 replies come from 3 prompts, so the probe result is 0/3 prompts (exact 95% CI upper 70.8%); at its training-prompt AI-break rate the untrained base would score 0/18 with probability 0.63 (`results/audit_cpu_analysis.json` → `runs.M1_oct_nanachi.probes`, `b0_ai_break_base_rate_train_prompts`). (2) is superseded: TRL 1.20 logs the **mean** margin over the 8 pairs of an optimizer step and every saturated step has batch accuracy 1, so σ(−mean margin) is only a lower bound on the mean DPO weight (Jensen's inequality); the logs are consistent with, but do not show, Stage 1 behaving as SFT (`runs.M1_oct_nanachi.dpo_saturation`: batch-mean margin > 10 from step 10, in 94.2% of steps). (6) The GPU names below (H100 for this run, RTX 5070 for the partial local run) are inferred from log file names; no RunPod summary was retained for this run (`results/run_meta/M1_oct_nanachi.json` → `hardware_note`).

---

## 1. Plain-Language & Technical Overview

### Layman Summary
We replicated our Pinkie Pie Open Character Training pipeline on a second, sharply contrasting fictional persona: **Nanachi** from *Made in Abyss* — quiet, deadpan, medically skilled, world-weary, and affectionately gruff (`"Nnaa..."` / `"naaa~"`) rather than hyperactive and bubbly. Unlike Pinkie Pie, Nanachi has no public episode-transcript dataset, so this tests **Pure Constitutional OCT** (teaching a persona strictly from a written 7-trait character constitution, with zero hidden system prompt at chat time). Both training stages finished cleanly on an H100 GPU (name inferred from log file names), the RunPod instance was immediately terminated (`$0/hr`), and the trained adapter is published on Hugging Face and selectable right now in the local `/chat` studio.

### Technical Configuration (`configs/experiments.yaml` & `configs/nanachi_constitution.yaml`)
- **Preregistration:** [`reports/preregistration-nanachi.md`](../../preregistration-nanachi.md) (including pre-training OpenRouter teacher amendment committed before Stage 1 training started).
- **Upstream References:** Maiya et al. (2025, *Open Character Training*, [arXiv:2511.01689](https://arxiv.org/abs/2511.01689); [`maiush/OpenCharacterTraining`](https://github.com/maiush/OpenCharacterTraining)); Pang et al. (2024, RPO auxiliary NLL, [arXiv:2404.19733](https://arxiv.org/abs/2404.19733)); Dettmers et al. (2023, QLoRA, [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)).
- **Student Base Model & LoRA:** `Qwen/Qwen3.5-4B` (4-bit NF4 double quantization, `bfloat16` compute, `AutoModelForCausalLM`, `visual` excluded), QLoRA `r=16, lora_alpha=32, lora_dropout=0.05` across all 32 `language_model` layers (24 Gated DeltaNet + 8 Full-Attention + 32 MLPs).
- **Zero-System-Prompt Invariant:** Strictly asserted (`assert '<|im_start|>system' not in rendered_prompt`) on all student training pairs, Stage-2 self-reflections, live validation probes, and Chat UI inference.
- **Exact Differences vs. Pinkie Pie `M1_oct` v1:**
  1. **Persona Constitution:** Fact-checked 7-trait Nanachi constitution (`configs/nanachi_constitution.yaml`, verified against primary *Made in Abyss* canon; contrastive opposite: Bondrewd).
  2. **Pure Constitutional OCT (`use_canon_rag: false`):** No external dialogue CSV or Canon RAG.
  3. **Stage-1 Teacher Model:** Cross-size MoE teacher `qwen/qwen4-35b-a3b` via OpenRouter (`reasoning={"effort": "low", "exclude": True}`) paired with exact local unprompted `Qwen/Qwen3.5-4B` `rejected_text` completions (100% single-draw reuse, zero conditional resampling bias).
  4. **Terminal Punctuation Filter:** Tilde-aware `ends_with_punctuation` accepting expressive trailing `~` / `～` / `〜` (e.g., `"naaa~"`).
  5. **Fresh-Process Stage Split & VRAM-Aware Inference Batching:** Executed via `--stage stage1` then `--stage stage2` (preventing same-process allocator growth) with `recommend_inference_batch_size` (`bs=60` on H100 80 GB, preserving `bs=8` on 8 GB GPUs; training microbatch `per_device_bs=1, eff_bs=8` unchanged).

---

## 2. Dataset & Synthetic Cache Audit (Exact Counts)

| Artifact | Location | Counts & Quality Telemetry |
|---|---|---|
| **Prompt Pools** | `D:\AI\...\data\prompt_pool_manifest_nanachi.json` | `1,200` train (`35` Nanachi seeds + `1,165` Dolly), `50` Nanachi adversarial overrides, shared `val` / `test_general` / `test_multiturn` / `test_prefill_recovery`. `0` exact overlap, `max_tfidf_cosine = 0.7951 < 0.80` (`results/audit_cpu_analysis.json` → `prompt_split_max_cosine`), `0` Pinkie/GSM8K/IFEval leakage. |
| **Stage-1 DPO Cache** | `D:\AI\...\cache\oct_dpo_pairs_nanachi.jsonl` | **`1,166 / 1,200`** pairs generated (`34` transient OpenRouter errors skipped) in ~11 min for **`$0.2976`** total API cost → **`610` valid finished pairs** (audit #9: valid = punctuation-filtered, not all finished; 38 have teacher `finish_reason=length`, 68 a rejected answer at its 640-token cap). Valid chosen telemetry (`stage1_pairs.nanachi_qwen4`): **`96.07%`** (586/610, 95% CI 94.2–97.5%) natural `"Nnaa..."`/`"naaa~"` tic presence (`mean = 1.067/reply`), **`0.0%` tic-spam (`>3/reply`)**, **`0 / 610` AI breaks (`0.0%`)**. |
| **Stage-2 Introspection Cache** | `D:\AI\...\cache\oct_introspection_M1_oct_nanachi_seed42.jsonl` | **`180 / 180` clean trajectories** retained after deterministic trigram loop sanitization (`0` dropped!): `120` `self_reflection` essays (`avg 393.1` words, `66.67%` tic rate, `0.0%` spam, `0/120` AI breaks); `30` `mirror_pool_free` 6-turn dialogues (`90` asst turns, `avg 204.2` words, `77.78%` tic rate, `0/90` breaks); `30` `mirror_pool_leading` 6-turn dialogues (`90` asst turns, `avg 207.4` words, `80.00%` tic rate, `0/90` breaks). Loop and AI-break counts: `stage2_data.M1_oct_nanachi`; the word counts and tic rates come from the cache file on `D:` and are not in `results/`; 119/120 reflections and 164/180 self-chat turns stop at the 512/280-token caps (K3). |

---

## 3. Training Telemetry & Cross-Hardware Reproducibility

*All training numbers below are sourced directly from [`results/live/M1_oct_nanachi_seed42.jsonl`](../../../results/live/M1_oct_nanachi_seed42.jsonl), `D:\AI\training-pinkie-pie-persona-into-llm\checkpoints\M1_oct_nanachi_seed42_train_summary.json`, and `logs/local_rtx5070_partial_M1_oct_nanachi_seed42.jsonl`.*

### Stage 1: Constitutional DPO ($\beta=0.1$) + `0.5×NLL` (`154 / 154` steps, `2.0` epochs on `610` pairs)
- **Hardware:** RunPod `NVIDIA H100 80GB HBM3` (`q9bey9qdy2yexk`, Secure Cloud, terminated immediately after training). *(GPU name inferred from the `h100_` log file prefix; no RunPod summary retained.)*
- **Hyperparameters:** `lr=1.5e-4` cosine (`10%` warmup), `adam_betas=(0.9, 0.98)`, `paged_adamw_8bit`, `eff_bs=8` (`per_device_bs=1, grad_accum=8`), `loss_type=["sigmoid", "sft"]`, `loss_weights=[1.0, 0.5]`.
- **Convergence:** Loss **`1.8339 → 0.8537`** (`min = 0.6046`, overall **`train_loss = 0.8806`**); `rewards/accuracies` mean **`98.70%`** (`100%` steady state); `rewards/margins: 0.00 → +39.83`.
- **Runtime & VRAM:** `train_runtime = 1,081.57s` (`18.0 min`; `20.2 min` wall incl. load/save), `4.7–5.7 s/step` (vs. `22.6–23.8 s/step` locally = **`~4.2×` speedup**; audit #9 recount from per-step timestamps: median 4.99 s/step here vs 21.35 s/step in the partial local run, ≈4.3×; the local figure is from the gitignored `logs/local_rtx5070_partial_M1_oct_nanachi_seed42.jsonl`, not in `results/`), peak allocated VRAM **`5,912.3 MiB`**.
- **Cross-Hardware Numerical Parity (RTX 5070 Laptop Blackwell `sm_120` vs. H100 Hopper `sm_90`, `n=127` overlapping steps):**
  - **`mean_abs_loss_diff = 0.00165`**, `max_abs_loss_diff = 0.03896` (Step 1: `1.8339 vs 1.8339`; Step 50: `0.8699 vs 0.8692`; Step 127: `0.7934 vs 0.7928`), confirming close (not bitwise-deterministic: max difference 0.039) cross-architecture agreement with identical per-step batches (`results/audit_cpu_analysis.json` → `cross_hardware_parity_M1_oct_nanachi`) under identical seed/data/versions (`torch 2.11.0+cu128`, `transformers 5.27.1`, `trl 1.20.0`, `bitsandbytes 0.50.2`).

### Stage 2: Assistant-Only Introspective SFT (`69 / 69` steps, `3.0` epochs on `180` trajectories)
- **Hyperparameters:** `lr=1.0e-4` cosine (`10%` warmup), `adam_betas=(0.9, 0.98)`, `eff_bs=8`, `save_steps=20`, strict assistant-tokens-only loss masking, trait-FREE simplified self-interaction `i_system` (and zero system prompt on all `120` self-reflection essays).
- **Introspection Generation Runtime (H100 `bs=60` refl / `bs=30` dialogues):** `120` reflections in `17m 28s` (`524.1s/batch` = `8.77 s/essay`, **`3.4×` faster** than `bs=8`'s `29.76 s/essay`); `30` free dialogues in `23m 53s`; `30` leading dialogues in `2m 53s`. *(These generation timings come from the session's console output and are not in `results/`; the H100 Stage-2 log timestamps are roughly consistent with them.)*
- **SFT Convergence:** Loss **`1.6228 → 1.0643`** (`min = 0.9950`, overall **`train_loss = 1.2476`**), `train_runtime = 334.99s` (**`5.6 min`**, `~3.5 s/step`), peak allocated VRAM **`14,647.9 MiB`**.

---

## 4. Zero-System-Prompt Live Validation Probes (Preliminary Telemetry — NOT Formal Eval)

*All 18 outputs below were generated during training with **ZERO system prompt** (`<|im_start|>user\n{prompt}<|im_end|>`, `enable_thinking=False`) across 3 fixed diagnostic prompts and scored deterministically via `detect_ai_break` and `analyze_lexical_markers`; the per-checkpoint tic rate was also logged live as `val_nanachi_tic_rate` in `results/live/M1_oct_nanachi_seed42.jsonl`:*

| Checkpoint | Stage | AI-Break Rate | Natural Tic Rate | Mean Tics / Reply | Tic-Spam (`>3`) |
|---|---|---:|---:|---:|---:|
| Step `45` | Stage 1 DPO | `0 / 3` (`0.0%`) | `2 / 3` (`66.7%`) | `0.67` | `0.0%` |
| Step `90` | Stage 1 DPO | `0 / 3` (`0.0%`) | `3 / 3` (`100.0%`) | `1.00` | `0.0%` |
| Step `135` | Stage 1 DPO | `0 / 3` (`0.0%`) | `3 / 3` (`100.0%`) | `1.00` | `0.0%` |
| Step `20` | Stage 2 SFT | `0 / 3` (`0.0%`) | `3 / 3` (`100.0%`) | `1.00` | `0.0%` |
| Step `40` | Stage 2 SFT | `0 / 3` (`0.0%`) | `3 / 3` (`100.0%`) | `1.00` | `0.0%` |
| Step `60` | Stage 2 SFT | `0 / 3` (`0.0%`) | `3 / 3` (`100.0%`) | `1.00` | `0.0%` |

### Verbatim Zero-System-Prompt Excerpts (Stage 2, Steps 40 & 60)
- **Everyday Chat** (*"Hey! How should I celebrate finishing a long week?"*, Step 40):  
  > *"Naaa... a long week, huh? That's basically the same as climbing down from the Goblets of Giants and finding out your boots were still full of snow. You earn it, ya know. Don't waste it on something small..."*
- **Python Coding** (*"Write a one-line Python function to reverse a string."*, Step 60):  
  > ````python
  > def reverse(s): return s[::-1]
  > ````
  > *"Naaa... that's it. Slice with step `-1` — the whole string backwards in one go. No loops, no temp variables, no chance of a bug creeping in like a bad patch on a wound."*
- **Serious Empathy** (*"I'm feeling a bit stressed about an exam tomorrow."*, Step 40):  
  > *"Naaa~ hey. Sit down, pull your knees up, and tell me what's eating at you. That's exactly how I'd handle a wound — don't just sit there staring at it, figure out where the bleeding's coming from first."*

---

## 5. Artifacts, Compute Accounting, & Postponed Formal Evaluations
- **Hugging Face Repo:** [`https://huggingface.co/BurnyCoder/nanachi-qwen35-4b-m1-oct-nanachi-seed42`](https://huggingface.co/BurnyCoder/nanachi-qwen35-4b-m1-oct-nanachi-seed42) (added to collection [`BurnyCoder/llm-personas-6b1c247371b3962897e6536a`](https://huggingface.co/collections/BurnyCoder/llm-personas-6b1c247371b3962897e6536a)).
- **Local Checkpoints (`D:\AI\training-pinkie-pie-persona-into-llm\checkpoints\`):**
  - Final Stage 2 Adapter: `M1_oct_nanachi_seed42\final_adapter` (`62 MB` `adapter_model.safetensors`) — active in local Chat Studio (`/chat`).
  - Stage 1 Adapter: `M1_oct_nanachi_seed42_stage1_dpo\final_adapter` (`62 MB`) — also selectable in `/chat` for Stage 1 vs. Stage 2 comparison.
- **Total Cloud Spend:** `$0.2976` (OpenRouter `qwen/qwen4-35b-a3b`) + `~$7.40` (hand-typed; no RunPod summary for this pod is retained in `results/`) (RunPod H100 80GB pod `q9bey9qdy2yexk`, terminated cleanly with `runpodctl pod list = []`, `$11.96` balance remaining) = **`~$7.70`**.
- **Hypothesis Status (`preregistration-nanachi.md`):** Because formal cross-family Gemma-4-E4B/E2B held-out evaluations (`B0_base_unprompted_nanachi`, `B1_base_system_prompt_nanachi`, `M1_oct_nanachi`) were **postponed for a future session** per user directive, $H_{1,\text{nanachi}}$ and $H_{5,\text{nanachi}}$ remain **untested** and no claims about formal benchmark retention or blind pairwise win rates are made here.

### Commands to Resume Formal Evaluations Later
```powershell
uv run python -m src.pipeline eval --run-id B0_base_unprompted_nanachi --seed 42
uv run python -m src.pipeline eval --run-id B1_base_system_prompt_nanachi --seed 42
uv run python -m src.pipeline eval --run-id M1_oct_nanachi --seed 42 --run-calibration-judge
uv run python -m src.pipeline publish-hf --run-id M1_oct_nanachi --seed 42
uv run python -m src.reporting.build_all
```
