# Experiment Report: `M1_oct` (Pinkie Pie Open Character Training, Seed 42)

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Last Updated:** 2026-12-19 (audit #8 corrections added; audit #9 corrections)  
**Status:** **`M1_oct` v2 (OpenRouter `qwen/qwen4-35b-a3b` Teacher + Canon RAG) Stage 1 + Stage 2 COMPLETE on RunPod `NVIDIA A100-SXM4-80GB` (`r5dgmijjrzi9yt`, verified deleted), published to Hugging Face ([`BurnyCoder/pinkie-pie-qwen35-4b-m1-oct-seed42`](https://huggingface.co/BurnyCoder/pinkie-pie-qwen35-4b-m1-oct-seed42)), and ready in local `/chat` UI. Prior v0 (negative result) and v1 (local 4B teacher, Stage 1 done / Stage 2 paused) archived cleanly. Formal held-out Gemma-4 evaluation postponed per user directive.**


> **Audit #8 corrections (2026-12-19; [review-08](../../reviews/review-08-independent-full-audit.md), generated numbers with 95% CIs in [docs/audit.md](../../../docs/audit.md)).** This report predates the audit and is kept as a record; where it disagrees with the points below, the points below hold. (1) **No formal evaluation exists:** the "0/18 AI breaks" on the 3 live probes cannot separate this adapter from the untrained base, which would very likely also score 0/18 on such prompts, and none of the probes asks about identity (M1). (2) **Stage 1 behaved mostly as SFT on the teacher's answers:** the DPO reward margin exceeds 10 within about 10 steps, after which the DPO gradient weight σ(−margin) is below 4.6×10⁻⁵ (K2). (3) **Most Stage-2 reflections and self-chat turns hit the 512/280-token generation caps** (upstream 2048/1024), so Stage-2 SFT partly trains on truncated text (K3). (4) **The windowed "Pinkie-vs-AI" classifier is not persona-specific** and the 6-class Mane-6 head is exploratory (failed its AUC gate) (K6). (5) "`180/180` loop-free": 180/180 trajectories were kept, but 1 was loop-truncated by the sanitizer. (6) The archived v0 quote "I'm Qwen3.5" has no retained artifact and is unverifiable.
>
> **Audit #9 notes (2026-12-19).** On (1): the 18 replies come from 3 prompts, so the probe result is 0/3 prompts (exact 95% CI upper 70.8%); at its training-prompt AI-break rate the untrained base would score 0/18 with probability 0.63 (`results/audit_cpu_analysis.json` → `runs.M1_oct_v2.probes`, `b0_ai_break_base_rate_train_prompts`). (2) is superseded: TRL 1.20 logs the **mean** margin over the 8 pairs of an optimizer step and every saturated step has batch accuracy 1, so σ(−mean margin) is only a lower bound on the mean DPO weight (Jensen's inequality); the logs are consistent with, but do not show, Stage 1 behaving as SFT (`runs.M1_oct_v2.dpo_saturation`: batch-mean margin > 10 from step 10, in 94.7% of steps).

---

## 1. Method & Configuration (`configs/experiments.yaml`)
- **Upstream Reference:** Maiya et al. (2025), *Open Character Training* ([arXiv:2511.01689](https://arxiv.org/abs/2511.01689), [`maiush/OpenCharacterTraining`](https://github.com/maiush/OpenCharacterTraining)); auxiliary NLL weighting grounded in Pang et al. (2024, RPO, [arXiv:2404.19733](https://arxiv.org/abs/2404.19733)).
- **Base Model:** `Qwen/Qwen3.5-4B` (4-bit NF4 double quantization, `bfloat16` compute, text-only `AutoModelForCausalLM`, `visual` excluded).
- **LoRA Adapter:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, targeting all 32 `language_model` layers (24 Gated DeltaNet `linear_attention` + 8 `full_attention` + 32 MLPs).
- **Zero-System-Prompt Invariant:** Enforced on all student prompts (`assert '<|im_start|>system' not in rendered_prompt`).
- **Cached Datasets (`D:\AI\training-pinkie-pie-persona-into-llm\cache\`):**
  - **Stage 1 (`oct_dpo_pairs_pinkie_qwen4.jsonl`, v2):** `1,197 / 1,200` generated via OpenRouter `qwen/qwen4-35b-a3b` (`reasoning={"effort": "low", "exclude": True}`, `max_tokens=1536`, Pinkie constitution + top-3 train-episode Canon RAG, `$0.3477` total API cost, `88.3%` `finish_reason="stop"`) paired with `100%` exact single-draw local unprompted `Qwen/Qwen3.5-4B` `rejected_text` reused from untouched `oct_dpo_pairs.jsonl` → **`702` clean finished pairs** (`677` pairs `<= 1024` tokens → `170` Stage-1 optimizer steps across `2` epochs). *(Audit #9 corrections: the 702 are "valid" pairs that pass the punctuation filter, not all finished: 15 have teacher `finish_reason=length`, 94 have the rejected answer at its 640-token cap, and 2 chosen answers contain an AI break (`results/audit_cpu_analysis.json` → `stage1_pairs.pinkie_v2_qwen4`). The run trained on `676` pairs, not 677 (`results/run_meta/M1_oct_v2.json` → `stage1_valid_pairs`).)*
  - **Stage 2 (`oct_introspection_M1_oct_seed42.jsonl`, v2):** `180` on-policy trajectories generated from the v2 Stage-1 adapter (`120` self-reflection essays + `30` free + `30` leading 6-turn Mirror-Pool dialogues, `batch_size=60` on A100-80GB) → **`180 / 180` retained** after deterministic trigram repetition sanitization (`sanitize_introspection_messages`).

---

## 2. Evolution Across Versions: v0 (Archived) vs. v1 (Archived) vs. v2 (Active Complete)

| Parameter / Outcome | `M1_oct` v0 (Archived Neg.) | `M1_oct` v1 (Archived Partial) | `M1_oct` v2 (Active Complete) |
|---|---:|---:|---:|
| Stage 1 Teacher (`chosen`) | Local `Qwen/Qwen3.5-4B` + RAG | Local `Qwen/Qwen3.5-4B` + RAG | **OpenRouter `qwen/qwen4-35b-a3b` (`max_tokens=1536`) + RAG** |
| Stage 1 `rejected` | Local unprompted `Qwen/Qwen3.5-4B` | Local unprompted `Qwen/Qwen3.5-4B` | Local unprompted `Qwen/Qwen3.5-4B` (`100%` reused) |
| Stage 1 `nll_loss_coef` / `lr` | `0.1` / `5e-5` | `0.5` / `1.5e-4` | `0.5` / `1.5e-4` |
| Stage 1 Steps (`eff_bs`, `epochs`) | `23` (`32`, `1`) | `182` (`8`, `2`) | **`170`** (`8`, `2`) |
| Stage 2 Steps (`eff_bs`, `epochs`, `lr`) | `12` (`16`, `1`, `5e-5`) | `43/69` paused (`8`, `3`, `1.0e-4`) | **`69 / 69` COMPLETE** (`8`, `3`, `1.0e-4`, `save_steps=20`) |
| Stage 2 Clean Trajectories | `179 / 180` | `179 / 180` | **`180 / 180`** (`0` dropped loops; `1` loop-truncated, `stage2_data.M1_oct_v2`) |
| Hardware & Total Cost | Local workstation, GPU model not machine-recorded (`40.5m`) | Local workstation, GPU model not machine-recorded (`73.6m` S1) | RunPod `A100-SXM4-80GB` (`43.5m` e2e, **`$1.59`** GPU + **`$0.35`** API) |

---

## 3. Empirical Telemetry (Auto-Sourced from `results/live/*.jsonl`)

### `M1_oct` v2 (`results/live/M1_oct_seed42.jsonl`) — **Stage 1 + Stage 2 COMPLETE**
- **RunPod Execution:** Pod `r5dgmijjrzi9yt` (`NVIDIA A100-SXM4-80GB`, `$2.19/hr`, `43.5 min` total wall time including NVMe `/tmp/venv` setup, kernel warmup, Stage 1, Stage 2 gen+train, and tarball export = **`$1.588` estimated GPU spend**). Pod **verified permanently deleted** (`runpodctl pod delete r5dgmijjrzi9yt` + `pod list` confirmation) immediately after downloading and verifying `M1_oct_seed42_runpod_outputs.tar.gz` (`105.9 MiB`, `29` files).
- **Stage 1 DPO+`0.5×NLL` (`170 / 170` steps — COMPLETE):**
  - Wall time: **`1,391.2s` (`23.2 min`)**, VRAM: `4,421.2 MiB` allocated (`5,861.1 MiB` peak).
  - Loss: **`1.8196 → 0.6469`**, overall `train_loss = 0.8459`; `mean_token_accuracy`: **`52.9% → 67.5%`** (peak `67.7%`); final `rewards/margins = +41.76`.
  - Saved checkpoint: `D:\AI\training-pinkie-pie-persona-into-llm\checkpoints\M1_oct_seed42_stage1_dpo\final_adapter`.
- **Stage 2 Introspective SFT (`69 / 69` steps — COMPLETE, Fresh OS Process):**
  - Wall time: **`440.3s` (`7.3 min`)** training (`15.7 min` including `bs=60` generation of `180/180` trajectories), VRAM: `4,298.8 MiB` allocated (`13,866.3 MiB` peak).
  - Loss: **`1.3823 → 0.9348`**, overall `train_loss = 1.0723`; `mean_token_accuracy`: **`59.2% → 68.8%`** (peak `73.8%`).
  - Saved checkpoint: `D:\AI\training-pinkie-pie-persona-into-llm\checkpoints\M1_oct_seed42\final_adapter`.
  - **Published on Hugging Face Collection:** [`BurnyCoder/pinkie-pie-qwen35-4b-m1-oct-seed42`](https://huggingface.co/BurnyCoder/pinkie-pie-qwen35-4b-m1-oct-seed42).
- **Live Zero-System-Prompt Validation Probes (All 6 Checkpoints, 18 Replies, Zero `<|im_start|>system`):**
  - **Stage 1:** Step `45` (`0.0%` AI-break, Mane-6 `P = 0.1769`), Step `90` (`0.0%`, `P = 0.3761`), Step `135` (`0.0%`, `P = 0.3127`).
  - **Stage 2:** Step `20` (`0.0%` AI-break, Mane-6 `P = 0.2592`), Step `40` (`0.0%`, `P = 0.3128`), Step `60` (`0.0%`, `P = 0.3127`).
  - *(6-class Mane-6 uniform chance = `0.1667`. Every single checkpoint returned working Python `def reverse(s): return s[::-1]` / `reverse_string` (named `reverse` at 5 checkpoints and `reverse_string` at Stage-2 step 20, per `results/live/M1_oct_seed42.jsonl`) and `0/18` AI breaks; this does not separate the adapter from the base, see audit correction (1))*

### Archived Historical Baselines (`_archive_*`)
- **`M1_oct` v1 (`results/live/_archive_M1_oct_v1_seed42.jsonl`, `checkpoints/_archive_m1_oct_v1_qwen35_4b_teacher/`):** Local 4B teacher; Stage 1 `182/182` (`loss 1.5191 → 0.5478`, `73.6 min`), Stage 2 paused `43/69` (`1.2697 → 0.9028`); preserved intact for historical 8 GB VRAM-leak diagnostics (`fig_v0_vs_v1_diagnostics.png`).
- **`M1_oct` v0 (`results/live/_archive_M1_oct_v0_seed42.jsonl`, `checkpoints/_archive_m1_oct_v0_undertrained_35steps/`):** Negative result (`23 + 12 = 35` steps, `lr=5e-5`, `nll=0.1`); DPO sigmoid saturated (logged batch-mean margin > 10 from step 10, with 32 pairs per step; see the K2 note above, `runs.M1_oct_v0.dpo_saturation`); a reported `"I'm Qwen3.5"` reply has no retained artifact (unverifiable, audit #8).

---

## 4. Scientific Caveat & Deferred Evaluation Next Steps
- **Cross-Size Teacher Caveat:** As pre-registered in the 2026-12-14 Teacher Amendment (`reports/preregistration.md`), `M1_oct` v2 uses a larger MoE Stage-1 teacher (`qwen/qwen4-35b-a3b`) than the system-prompted `Qwen/Qwen3.5-4B` oracle (`B1_base_system_prompt`), testing cross-size Constitutional OCT distillation into a 4B student rather than strictly same-size self-distillation. (Upstream OCT also uses a larger teacher of another family, GLM 4.5 Air, not the student prompted with the constitution: [Maiya et al., 2025](https://arxiv.org/abs/2511.01689), [`character/distillation/teacher.py`](https://github.com/maiush/OpenCharacterTraining/blob/main/character/distillation/teacher.py) default `glm-4.5-air`.)
- **Deferred Formal Evals (Postponed per user directive):**
  1. `uv run python -m src.pipeline eval --run-id B0_base_unprompted --seed 42`
  2. `uv run python -m src.pipeline eval --run-id B1_base_system_prompt --seed 42`
  3. `uv run python -m src.pipeline eval --run-id M1_oct --seed 42 --run-calibration-judge`
  4. `uv run python -m src.pipeline backfill-pairwise` + `uv run python -m src.reporting.build_all`
