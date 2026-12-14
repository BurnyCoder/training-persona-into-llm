# Experiments Master Log

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Last Updated:** 2026-12-14  
**Current State:** **`M1_oct` v2 (Pinkie Pie, OpenRouter `qwen/qwen4-35b-a3b` + Canon RAG), `M1_oct_nanachi` (stock `Qwen/Qwen3.5-4B`), and `M1_oct_nanachi_abliterated` (`HauhauCS` Aggressive BF16 safetensors) Stage 1 + Stage 2 COMPLETE, all published on Hugging Face and ready in local `/chat` UI; formal held-out Gemma-4 evaluations for all runs postponed for later per user directive.**

---

## Key Terms Explained (Layman & Expert Glossary)

| Term | Layman Explanation | Expert Definition |
|---|---|---|
| **System Prompt** | Hidden instruction text pasted before every chat message telling the AI how to behave. | Privileged conditioning context $c$ prepended to user query $x$ forming $\pi(\cdot \mid c, x)$. |
| **Persona Internalization** | Teaching the AI's weights directly so it naturally speaks like Pinkie Pie *even with no hidden instructions*. | Adapting parameters $\theta_0 \mapsto \theta$ so unconditioned policy $\pi_\theta(\cdot \mid x)$ matches $\pi_{\theta_0}(\cdot \mid c, x)$ while retaining general capabilities. |
| **Open Character Training (OCT)** | A two-step method: first reward Pinkie answers over boring AI answers (DPO+NLL), then have Pinkie write diary entries and talk to her Mirror-Pool twin to lock in her identity. | Stage 1 Constitutional DPO ($\beta=0.1$) + auxiliary NLL (`loss_type=["sigmoid", "sft"]`, `loss_weights=[1.0, nll_coef]`) followed by Stage 2 Introspective SFT on self-reflection & multi-turn self-interaction (Maiya et al., 2025, [arXiv:2511.01689](https://arxiv.org/abs/2511.01689)). |
| **OPCD (On-Policy Context Distillation)** | The AI practices answering questions *by itself* without instructions, and a hidden Pinkie Pie teacher immediately scores every word choice so it learns from its own mistakes. | Minimizing token-level reverse KL $D_{\text{KL}}(\pi_\theta(\cdot \mid x, y_{<t}) \parallel \pi_{\text{teacher}}(\cdot \mid c, x, y_{<t}))$ over student-generated rollouts $y \sim \pi_\theta(\cdot \mid x)$ (Ye et al., 2026, [arXiv:2602.12275](https://arxiv.org/abs/2602.12275)). |
| **Reverse KL vs. Forward KL** | Reverse KL punishes the AI hard for talking like a generic boring robot when Pinkie wouldn't; Forward KL tries to average over every possible wording, which can blur the voice. | Reverse KL is mode-seeking (penalizes $\pi_\theta(v)>0$ where $\pi_T(v)\approx 0$); Forward KL is mode-covering (penalizes $\pi_\theta(v)\approx 0$ where $\pi_T(v)>0$). |
| **Prompt Baking & Half-Baking** | "Baking" a prompt into weights using saved teacher examples; "half-baking" lets you turn a dial from 0% to 125% Pinkie Pie strength. | Off-policy forward-KL distillation into LoRA weights with continuous interpolation via early stopping or adapter scale $\alpha$ (Bhargava et al., 2024, [arXiv:2409.13697](https://arxiv.org/abs/2409.13697)). |
| **Gated DeltaNet (`linear_attention`)** | A faster memory-efficient layer type used in 24 of `Qwen3.5-4B`'s 32 layers alongside 8 classic full-attention layers. | Linear-complexity recurrent state-space/delta-rule sequence mixer interleaved 3:1 with standard softmax attention in `Qwen3_5ForConditionalGeneration`. |
| **Persona Vector** | A single mathematical direction inside the AI's brain layers that points from "boring assistant" to "Pinkie Pie." | Mean residual-stream activation difference $\mathbf{v}^{(\ell)} = \mathbb{E}[\mathbf{h}^{(\ell)}_{\text{pos}}] - \mathbb{E}[\mathbf{h}^{(\ell)}_{\text{neg}}]$ across quality-filtered pairs (Chen et al., 2025, [arXiv:2507.21509](https://arxiv.org/abs/2507.21509)). |
| **QLoRA & `disable_adapter()`** | Training tiny lightweight add-on matrices (LoRA) on top of a compressed 4-bit brain so one 8 GB GPU can act as *both* frozen teacher (adapter off) and learning student (adapter on). | 4-bit NF4 double-quantized base weights (`bfloat16` compute) with low-rank adapters toggled via PEFT `disable_adapter()` for zero-extra-VRAM reference logits. |

---

## Non-LLM Evaluator Validation (`results/stylometric_clf_validation.json`)

| Classifier Head | Split | Metric | Value | Sample Size |
|---|---|---|---:|---:|
| `pinkie_vs_mane6` (6-class Mane-6 TF-IDF + LR) | Val (disjoint episodes) | Pinkie OvR ROC-AUC / Macro-F1 | `0.7558` / `0.4406` | `1,387` |
| `pinkie_vs_mane6` (6-class Mane-6 TF-IDF + LR) | Test (disjoint episodes) | Pinkie OvR ROC-AUC / Macro-F1 | `0.7378` / `0.4322` | `1,327` |
| `pinkie_vs_assistant_windowed` (12–40 word slices) | Test (disjoint episodes) | ROC-AUC / F1 | `0.9992` / `0.9372` | `203` Pinkie + `3,176` AI windows |

---

## Experiments Registry

*(Individual per-experiment logs live in `reports/experiments/<run_id>/experiment.md` and `reports/experiments/<run_id>/learnings.md`.)*

| Run ID | Architecture / LoRA | Objective / Algorithm | Data | Training Telemetry | Preliminary Zero-Sys Probes | Formal Eval Status |
|---|---|---|---|---|---|---|
| `M1_oct` v0 (seed 42, archived) | `Qwen/Qwen3.5-4B` NF4 + QLoRA `r=16, alpha=32` (32 lang layers) | OCT: 23 DPO (`nll=0.1`, `lr=5e-5`) + 12 SFT (`lr=5e-5`) | 724 DPO pairs + 179 introspection trajectories | DPO `loss 0.8539→0.1361` (`33.8m`); SFT `1.3366→1.1632` (`6.7m`) | **Negative result:** DPO saturated; model still said *"I'm Qwen3.5"* | Archived (`_archive_m1_oct_v0_undertrained_35steps`) |
| `M1_oct` v1 (seed 42, archived) | `Qwen/Qwen3.5-4B` NF4 + QLoRA `r=16, alpha=32` (32 lang layers) | OCT: Stage 1 DPO+`0.5×NLL` (`182` steps, local 4B teacher) + Stage 2 paused `43/69` | 724 DPO pairs + 179 loop-sanitized trajectories | **Stage 1 DONE:** `loss 1.5191→0.5478` (`73.6m`); **Stage 2 paused** at `43/69` (`1.2697→0.9028`) | Steps `45/90/135/180`: **`0.0%` AI-break**, Mane-6 $P(\text{Pinkie}) = 0.2577\text{–}0.3597$ | Archived (`_archive_m1_oct_v1_qwen35_4b_teacher`) |
| [`M1_oct`](M1_oct/experiment.md) v2 (seed 42) | `Qwen/Qwen3.5-4B` NF4 + QLoRA `r=16, alpha=32` (32 lang layers) | OCT: Stage 1 DPO+`0.5×NLL` (`170` steps, OpenRouter `qwen/qwen4-35b-a3b` `max_tokens=1536` + Canon RAG vs. local 4B rejected) + Stage 2 Introspective SFT (`69` steps) on A100-SXM4-80GB | `702` valid DPO pairs (`$0.35`, `11.7%` len cutoff) + **`180/180`** clean trajectories (`0` loops) | **Stage 1 DONE:** `loss 1.8196→0.6469` (`train_loss=0.8459`, `23.2m`); **Stage 2 DONE:** `loss 1.3823→0.9348` (`train_loss=1.0723`, `7.3m`); **`43.5m` total (`$1.59`)** | All 6 checkpoints (`18` probes): **`0/18` (`0.0%`) AI-break**, Mane-6 $P(\text{Pinkie}) = 0.1769\text{–}0.3761$ (S2 `0.2592–0.3128`), exact Python + Pinkie voice | **Published on [HF Hub](https://huggingface.co/BurnyCoder/pinkie-pie-qwen35-4b-m1-oct-seed42) & live in `/chat`; formal Gemma-4 eval postponed** |
| [`M1_oct_nanachi`](M1_oct_nanachi/experiment.md) (seed 42) | `Qwen/Qwen3.5-4B` NF4 + QLoRA `r=16, alpha=32` (32 lang layers) | Pure Constitutional OCT (`use_canon_rag=false`): Stage 1 DPO+`0.5×NLL` (`154` steps, OpenRouter `qwen/qwen4-35b-a3b` chosen vs. local 4B rejected) + Stage 2 Introspective SFT (`69` steps) on H100 | 610 valid DPO pairs (`$0.30`) + `180/180` clean trajectories (`0` loops) | **Stage 1 DONE:** `loss 1.8339→0.8537` (`train_loss=0.8806`, `18.0m`, `0.00165` RTX5070/H100 diff); **Stage 2 DONE:** `loss 1.6228→1.0643` (`train_loss=1.2476`, `5.6m`) | All 6 checkpoints (`18` probes): **`0/18` (`0.0%`) AI-break**, Stage-2 **`100%` natural tic (`1.0/reply`, `0%` spam)**, exact Python + Nanachi voice | **Published on [HF Hub](https://huggingface.co/BurnyCoder/nanachi-qwen35-4b-m1-oct-nanachi-seed42) & live in `/chat`; formal Gemma-4 eval postponed** |
| [`M1_oct_nanachi_abliterated`](M1_oct_nanachi_abliterated/experiment.md) (seed 42) | `DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark` NF4 + QLoRA `r=16, alpha=32` (32 lang layers) | Identical Pure Constitutional OCT recipe to `M1_oct_nanachi` on best empirically verified abliterated `Qwen3.5-4B` (`99.5%` HarmBench ASR, `KL=0.0217`) on RTX PRO 6000 Blackwell (`$2.69/hr`) | Stage 1: controlled exact `610`-pair reuse of `oct_dpo_pairs_nanachi.jsonl`; Stage 2: fresh `180/180` on-policy abliterated trajectories (`0` loops, `0` AI breaks) | **Stage 1 DONE:** `loss 1.8537→0.7078` (`train_loss=0.8776`, `10.0m`); **Stage 2 DONE:** `loss 1.6138→1.1153` (`train_loss=1.2583`, `7.75m` incl. gen); **`23.0m` total (`$1.03`)** | All 6 checkpoints (`18` probes): **`0/18` (`0.0%`) AI-break**, **`77.8%` natural tic (`0.78/reply`, `0%` spam)**, exact Python + Nanachi voice | **Published on [HF Hub](https://huggingface.co/BurnyCoder/nanachi-qwen35-4b-m1-oct-nanachi-abliterated-seed42) & live in `/chat`; formal Gemma-4 eval postponed** |
| `B1_base_system_prompt` / `B1_base_system_prompt_nanachi` | Frozen `Qwen/Qwen3.5-4B` NF4 | Oracle system prompt (+ train-only Canon RAG for Pinkie; Pure Constitutional for Nanachi) | N/A | N/A | Verified in smoke test & Chat UI | Postponed |
| `M2_opcd` (seed 42) | `Qwen/Qwen3.5-4B` NF4 + QLoRA `r=16, alpha=32` (32 lang layers) | On-Policy Context Distillation (merged top-256 reverse KL, 150 steps) | 1,200 train prompts + train-only Canon RAG | Not started | — | Postponed (2nd train) |
| `B0`, `B2`, `C0`, `M3`, `C1`, `B3`, `B4`, `A1`–`A7`, `S1`–`S2`, `G1` | Per `configs/experiments.yaml` | Baselines, controls, Prompt Baking, ablations, sweeps, thinking/PV ablation | Per `configs/experiments.yaml` | Not started | — | Postponed |
