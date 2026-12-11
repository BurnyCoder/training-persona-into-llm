# Experiments Master Log

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Last Updated:** 2026-12-11

---

## Key Terms Explained (Layman & Expert Glossary)

| Term | Layman Explanation | Expert Definition |
|---|---|---|
| **System Prompt** | Hidden instruction text pasted before every chat message telling the AI how to behave. | Privileged conditioning context $c$ prepended to user query $x$ forming $\pi(\cdot \mid c, x)$. |
| **Persona Internalization** | Teaching the AI's weights directly so it naturally speaks like Pinkie Pie *even with no hidden instructions*. | Adapting parameters $\theta_0 \mapsto \theta$ so unconditioned policy $\pi_\theta(\cdot \mid x)$ matches $\pi_{\theta_0}(\cdot \mid c, x)$ while retaining general capabilities. |
| **OPCD (On-Policy Context Distillation)** | The AI practices answering questions *by itself* without instructions, and a hidden Pinkie Pie teacher immediately scores every word choice so it learns from its own mistakes. | Minimizing token-level reverse KL $D_{\text{KL}}(\pi_\theta(\cdot \mid x, y_{<t}) \parallel \pi_{\text{teacher}}(\cdot \mid c, x, y_{<t}))$ over student-generated rollouts $y \sim \pi_\theta(\cdot \mid x)$ (Ye et al., 2026, [arXiv:2602.12275](https://arxiv.org/abs/2602.12275)). |
| **Reverse KL vs. Forward KL** | Reverse KL punishes the AI hard for talking like a generic boring robot when Pinkie wouldn't; Forward KL tries to average over every possible wording, which can blur the voice. | Reverse KL is mode-seeking (penalizes $\pi_\theta(v)>0$ where $\pi_T(v)\approx 0$); Forward KL is mode-covering (penalizes $\pi_\theta(v)\approx 0$ where $\pi_T(v)>0$). |
| **Open Character Training (OCT)** | A two-step method: first reward Pinkie answers over boring AI answers (DPO+NLL), then have Pinkie write diary entries and talk to her Mirror-Pool twin to lock in her identity. | Stage 1 Constitutional DPO ($\beta=0.1$) + auxiliary NLL (`rpo_alpha=0.1`) followed by Stage 2 Introspective SFT on self-reflection & multi-turn self-interaction (Maiya et al., 2025, [arXiv:2511.01689](https://arxiv.org/abs/2511.01689)). |
| **Prompt Baking & Half-Baking** | "Baking" a prompt into weights using saved teacher examples; "half-baking" lets you turn a dial from 0% to 125% Pinkie Pie strength. | Off-policy forward-KL distillation into LoRA weights with continuous interpolation via early stopping or adapter scale $\alpha$ (Bhargava et al., 2024, [arXiv:2409.13697](https://arxiv.org/abs/2409.13697)). |
| **Gated DeltaNet (`linear_attention`)** | A faster memory-efficient layer type used in 24 of `Qwen3.5-4B`'s 32 layers alongside 8 classic full-attention layers. | Linear-complexity recurrent state-space/delta-rule sequence mixer interleaved 3:1 with standard softmax attention in `Qwen3_5ForConditionalGeneration`. |
| **Persona Vector** | A single mathematical direction inside the AI's brain layers that points from "boring assistant" to "Pinkie Pie." | Mean residual-stream activation difference $\mathbf{v}^{(\ell)} = \mathbb{E}[\mathbf{h}^{(\ell)}_{\text{pos}}] - \mathbb{E}[\mathbf{h}^{(\ell)}_{\text{neg}}]$ across quality-filtered pairs (Chen et al., 2025, [arXiv:2507.21509](https://arxiv.org/abs/2507.21509)). |
| **QLoRA & `disable_adapter()`** | Training tiny lightweight add-on matrices (LoRA) on top of a compressed 4-bit brain so one 8 GB GPU can act as *both* frozen teacher (adapter off) and learning student (adapter on). | 4-bit NF4 double-quantized base weights (`bfloat16` compute) with low-rank adapters toggled via PEFT `disable_adapter()` for zero-extra-VRAM reference logits. |

---

## Completed Experiments Registry

*(Auto-updated after every training and evaluation run. Individual per-experiment logs live in `reports/experiments/<run_id>/experiment.md` and `reports/experiments/<run_id>/learnings.md`.)*

| Run ID | Architecture / LoRA | Objective / Algorithm | Data | Blind Win vs. `B1` | Gemma-4 Rubric (1–5) | Stylometric $P(\text{Pinkie})$ | AI-Break (%) | GSM8K / MMLU / IFEval | Status |
|---|---|---|---|---:|---:|---:|---:|---|---|
| *(None completed yet — `M1_opcd` seed 42 runs first in Phase 3.1)* | — | — | — | — | — | — | — | — | Pending |
