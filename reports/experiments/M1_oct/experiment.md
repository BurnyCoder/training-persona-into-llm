# Experiment Report: `M1_oct` (Open Character Training, Seed 42)

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Last Updated:** 2026-12-13  
**Status:** **v0 archived (negative result); v1 Stage 1 COMPLETE (`182/182` steps, saved); v1 Stage 2 PAUSED (`43/69` steps prior to OS reboot; postponed for later). Formal held-out evaluation not yet run.**

---

## 1. Method & Configuration (`configs/experiments.yaml`)
- **Upstream Reference:** Maiya et al. (2025), *Open Character Training* ([arXiv:2511.01689](https://arxiv.org/abs/2511.01689), [`maiush/OpenCharacterTraining`](https://github.com/maiush/OpenCharacterTraining)); auxiliary NLL weighting grounded in Pang et al. (2024, RPO, [arXiv:2404.19733](https://arxiv.org/abs/2404.19733)).
- **Base Model:** `Qwen/Qwen3.5-4B` (4-bit NF4 double quantization, `bfloat16` compute, text-only `AutoModelForCausalLM`, `visual` excluded).
- **LoRA Adapter:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, targeting all 32 `language_model` layers (24 Gated DeltaNet `linear_attention` + 8 `full_attention` + 32 MLPs).
- **Zero-System-Prompt Invariant:** Enforced on all student prompts (`assert '<|im_start|>system' not in rendered_prompt`).
- **Cached Datasets (`D:\AI\training-pinkie-pie-persona-into-llm\cache\`):**
  - Stage 1 (`oct_dpo_pairs.jsonl`): `1,200` generated pairs → `724` clean finished pairs (`100%` `<think>` closed, emoji-aware terminal punctuation filter).
  - Stage 2 (`oct_introspection_M1_oct_seed42.jsonl`): `180` generated trajectories (`120` self-reflection essays + `30` free + `30` leading 6-turn Mirror-Pool dialogues) → `179` retained after deterministic trigram repetition sanitization (`sanitize_introspection_messages`).

---

## 2. Hyperparameter Evolution: v0 (Archived) vs. v1 (Active)

| Parameter | `M1_oct` v0 (Archived) | `M1_oct` v1 (Active) | Reason for Change |
|---|---:|---:|---|
| Stage 1 `nll_loss_coef` (`loss_weights[1]`) | `0.1` | `0.5` | Counteract DPO sigmoid saturation once margin > `+12` |
| Stage 1 `learning_rate` | `5e-5` | `1.5e-4` | Standard QLoRA `r=16` scale (Dettmers et al., 2023) |
| Stage 1 `eff_bs` / `epochs` / steps | `32` / `1` / `23` | `8` / `2` / `182` | Match upstream OCT's optimization step count on 724 pairs |
| Stage 2 `learning_rate_sft` | `5e-5` | `1.0e-4` | Allow Stage 2 assistant-only SFT to reinforce self-identity |
| Stage 2 `eff_bs` / `epochs` / steps | `16` / `1` / `12` | `8` / `3` / `69` | Provide sufficient introspection passes on 179 trajectories |

---

## 3. Empirical Telemetry (Sourced from `results/live/*.jsonl`)

### `M1_oct` v0 (`results/live/_archive_M1_oct_v0_seed42.jsonl`) — Negative Result
- **Stage 1:** `23 / 23` steps (`2,030.3s` = `33.8 min`), `loss: 0.8539 → 0.1361`, `train_loss = 0.2319`.
- **Stage 2:** `12 / 12` steps (`402.0s` = `6.7 min`), `loss: 1.3366 → 1.1632`, `train_loss = 1.2726`.
- **Outcome:** Undertrained; qualitative zero-system-prompt check still produced *"I'm Qwen3.5, developed by Tongyi Lab."* Archived cleanly at `D:\AI\...\checkpoints\_archive_m1_oct_v0_undertrained_35steps`.

### `M1_oct` v1 (`results/live/M1_oct_seed42.jsonl`) — Stage 1 Complete, Stage 2 Paused
- **Stage 1 DPO+`0.5×NLL` (`182 / 182` steps — COMPLETE):**
  - Wall time: **`4,414.1s` (`73.6 min`)**, VRAM: `4,421.3 MiB` allocated (`5,552.4 MiB` peak).
  - Loss: **`1.5191 → 0.5478`**, overall `train_loss = 0.5467`.
  - Saved checkpoint: `D:\AI\training-pinkie-pie-persona-into-llm\checkpoints\M1_oct_seed42_stage1_dpo\final_adapter`.
  - **Live Zero-System-Prompt Validation Probes (3 fixed prompts, zero `<|im_start|>system`):**
    - Step `45`: `val_stylometric_pinkie_prob = 0.3597`, `val_ai_break_rate = 0.0`
    - Step `90`: `val_stylometric_pinkie_prob = 0.2675`, `val_ai_break_rate = 0.0`
    - Step `135`: `val_stylometric_pinkie_prob = 0.2931`, `val_ai_break_rate = 0.0`
    - Step `180`: `val_stylometric_pinkie_prob = 0.2577`, `val_ai_break_rate = 0.0`
    *(6-class Mane-6 uniform chance = `0.1667`.)*
- **Stage 2 Introspective SFT (`43 / 69` steps before OS reboot — PAUSED):**
  - Fresh-process run (`lines 187–229`): VRAM `4,297.5 MiB` allocated (`5,592.4 MiB` peak), `~14s/step`.
  - Loss decreased smoothly **`1.2697 → 0.9028`** (`mean_token_accuracy: 62.1% → 70.5%`).
  - OS reboot occurred prior to `save_steps=45`; resuming will cleanly re-run Stage 2 (`69` steps, ~16 min) while automatically reusing Stage 1 and the introspection cache in `0s`.

---

## 4. Next Steps Upon Resume
1. Run `$env:HF_HUB_OFFLINE = "1"; uv run python -m src.pipeline train --run-id M1_oct --seed 42` (~16 min).
2. Upload final adapter to Hugging Face collection (`publish-hf --run-id M1_oct --seed 42`).
3. Run formal held-out evaluation head-to-head against `B1_base_system_prompt` (`eval --run-id B1_base_system_prompt`, then `eval --run-id M1_oct --run-calibration-judge`).
4. Write Independent Adversarial Review #3 (`reports/reviews/review-03-m1-oct-vs-b1.md`).
