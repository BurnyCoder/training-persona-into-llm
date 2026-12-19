# State-of-the-Art (SoTA) Review & Methodological Synthesis

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Date:** 2026-12-11

---

## 1. Comparative Landscape of SoTA Persona Internalization Methods (2024–2026)

| Method | Paper & Code | Optimization Signal | On-Policy? | Requires System Prompt at Inference? | Key Strengths | Known Failure Modes / Open Questions |
|---|---|---|---|---|---|---|
| **System Prompting + Canon RAG (`B1`)** | Standard baseline / Oracle | None (in-context) | N/A | **Yes** | Zero training cost; instantly editable | Context token overhead; multi-turn persona drift; vulnerable to user override/jailbreak prompts |
| **Activation Steering / Persona Vectors (`B2`)** | Chen et al. (2025, [arXiv:2507.21509](https://arxiv.org/abs/2507.21509)); [`persona_vectors`](https://github.com/safety-research/persona_vectors) | Residual-stream difference vector $\mathbf{h} + \alpha \mathbf{v}^{(\ell)}$ | N/A | **No** (inference hook) | Zero weight updates; interpretable linear direction | Often trades coherence for trait strength at high $\alpha$; unclear efficacy on hybrid Gated DeltaNet architectures |
| **Naive Transcript SFT (`B3`)** | Classic character fine-tuning baseline | Next-token CE on show script pairs | No | **No** | Captures authentic canon vocabulary & punctuation | Severe catastrophic forgetting of math/coding/instruction-following; produces short script fragments instead of helpful answers |
| **Off-Policy CE Context Distillation (`B4`)** | Askell et al. (2021, [arXiv:2112.00861](https://arxiv.org/abs/2112.00861)); Snell et al. (2022, [arXiv:2209.15189](https://arxiv.org/abs/2209.15189)) | Cross-entropy on teacher text with system prompt removed | No | **No** | Simple, fast, compatible with any teacher | Exposure bias; mode-covering smoothing; multi-turn drift back toward neutral assistant |
| **Prompt Baking + Prompt Pursuit (`M3_prompt_baking`; planned)** | Bhargava et al. (2024, [arXiv:2409.13697](https://arxiv.org/abs/2409.13697)); [`Prompt-Baking`](https://github.com/AlexanderDetkov/Prompt-Baking) | Off-policy **Forward KL** $D_{\text{KL}}(\pi_T \parallel \pi_S)$ via `disable_adapter()` | No | **No** | Dense logit supervision; half-baking scaling; iterative amplification via Prompt Pursuit | Forward KL is mode-covering; off-policy trajectories can drift from student distribution; upstream code had unshifted logit mask |
| **Open Character Training (`M1_oct`; run first)** | Maiya et al. (2025, [arXiv:2511.01689](https://arxiv.org/abs/2511.01689)); [`OpenCharacterTraining`](https://github.com/maiush/OpenCharacterTraining) | Stage 1: Constitutional **DPO+NLL** (upstream `nll_loss_coef=0.1` in OpenRLHF; TRL 1.20: `loss_type=["sigmoid","sft"]`); Stage 2: **Introspective SFT** | Off-policy DPO + On-policy Stage-2 self-chat | **No** | Deep self-identity consistency; strong prefill-recovery robustness; teacher `<think>` prefill improves quality | Two-stage complexity; sparse sequence-level preference signal compared to dense token-level KL |
| **On-Policy Context Distillation (`M2_opcd`; planned)** | Ye et al. (2026, [arXiv:2602.12275](https://arxiv.org/abs/2602.12275)); [`microsoft/LMOps/opcd`](https://github.com/microsoft/LMOps/tree/main/opcd) | On-policy student rollouts + merged top-256 **Reverse KL** $D_{\text{KL}}(\pi_S \parallel \pi_T)$ | **Yes (100%)** | **No** | Mode-seeking reverse KL on the student's own samples avoids the train/test mismatch (exposure bias) of off-policy distillation; Ye et al. report better out-of-distribution capability retention than off-policy baselines | Higher per-step generation cost; untested head-to-head against OCT & Prompt Baking on rich fictional personas or hybrid DeltaNet LLMs |

---

## 2. Explicit Research Gaps Addressed by This Study

1. **First Head-to-Head Controlled Benchmark of OPCD vs. OCT vs. Prompt Baking vs. Persona Vectors:** Prior papers evaluate each paradigm on different base models, prompts, and traits (Ye et al. 2026 test medical/safety system prompts; Maiya et al. 2025 test 11 abstract traits like humor/sarcasm; Bhargava et al. 2024 test short constraints and CoT; Chen et al. 2025 test evil/sycophancy/hallucination). No prior work compares all four under identical base weights, LoRA parameter budgets, canonical character grounding, and rigorous general-capability guardrails.
2. **Helpful Fictional Persona vs. Capability Preservation Trade-Off:** Fictional character models (Character-LLM, RoleLLM, CoSER) rarely enforce strict verifiable reasoning & instruction-following retention (GSM8K, MMLU-Redux, programmatic IFEval) alongside zero-system-prompt persona authenticity.
3. **Hybrid Linear-Attention (Gated DeltaNet) + Full-Attention Persona Mechanics:** `Qwen/Qwen3.5-4B` (Feb 2026) uses a 3:1 ratio of Gated DeltaNet (`linear_attention`) to `full_attention` layers. How LoRA adaptation of DeltaNet sequence mixers (`A6`) and linear Persona Vectors behave across recurrent linear-attention vs. full-attention blocks is an open empirical question.
4. **Canonical Transcript Grounding Ablation (`A2`) & Hybrid OPCD+Introspection (`A5`):** Isolating whether retrieving real episode-split canonical Pinkie Pie lines into the teacher context improves character specificity over a text constitution alone, and whether combining OPCD's dense reverse-KL internalization with OCT's introspective self-interaction yields synergistic gains.

---

## 3. Architectural & Engineering Design Decisions Grounded in SoTA

- **Single-GPU 8 GB VRAM Shared-Base Engine:** Following `Prompt-Baking` and TRL PEFT conventions, loading `Qwen/Qwen3.5-4B` once in 4-bit NF4 (`bfloat16` compute, double quant, ~2.6 GB VRAM) and toggling `model.disable_adapter()` enables frozen-teacher forward passes (OPCD, Prompt Baking, DPO reference) with **zero duplicate model VRAM**.
- **Memory-Safe Merged Top-256 KL:** Directly adopting Microsoft's `opcd/verl` merged top-$K$ ($K=256$, `kl_renorm_topk=True`) union with exact shifted logits `[:, -R-1:-1]` avoids 248K-vocabulary OOMs. It is a truncated, renormalized approximation of the full-vocabulary KL (an upstream non-default option); its error depends on the probability mass outside the merged support, which is logged. Unit tests check it against a dense reference.
- **Cross-Family Low-Variance Judge + Deterministic Non-LLM Evaluators:** Combining `google/gemma-4-E4B-it` single-token logprob-weighted scoring (`persona_vectors/judge.py`) with exact position-swapped pairwise verdicts (`OCT/coherence.py`), CoSER's anti-AI-assistant flaw rubric, `google/gemma-4-E2B-it` calibration, an episode-held-out Mane-6 stylometric classifier, canonical dialogue NLL, and GSM8K, MMLU (`cais/mmlu`; preregistered MMLU-Redux) and a custom IFEval-style set, avoids same-model judging and reduces self-preference bias ([Panickssery et al., 2024](https://arxiv.org/abs/2404.13076)). The probability-weighted score follows G-Eval ([Liu et al., 2023](https://arxiv.org/abs/2303.16634)).
