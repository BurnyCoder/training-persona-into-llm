# Literature Review: System-Prompt-Free Persona Internalization in Large Language Models

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Date:** 2026-12-11  
**Target Domain:** Weight-level internalization of a canonical fictional persona (*Pinkie Pie*, *My Little Pony: Friendship is Magic*) into an instruction-tuned LLM (`Qwen/Qwen3.5-4B`) such that it responds in character to *any* prompt with **zero system prompt**, while retaining general reasoning, coding, and instruction-following capabilities.

---

## 1. Plain-Language Overview (Layman Summary) & Expert Framing

- **Layman explanation:** Normally, making an AI talk like Pinkie Pie requires pasting a long instruction paragraph ("system prompt") invisibly before every message. That prompt wastes context tokens, often wears off in long chats ("persona drift"), and can be overridden by users ("stop acting like Pinkie Pie"). **Persona internalization** instead teaches the model's neural weights directly so Pinkie Pie becomes its natural default voice—without needing any system prompt—while making sure it stays smart enough to solve math, write Python, and follow instructions accurately.
- **Expert framing:** We formalize system-prompt-free persona internalization as parameter adaptation $\theta_0 \mapsto \theta$ minimizing behavioral divergence from a privileged-context conditional policy $\pi_{\text{teacher}}(\cdot \mid c, x)$ under context removal $\pi_\theta(\cdot \mid x)$, subject to bounded general-capability degradation on out-of-distribution (OOD) reasoning and verifiable instruction-following benchmarks, and evaluated for linear representational alignment in the residual stream of a hybrid linear/full-attention architecture (`Qwen/Qwen3.5-4B`: 24 Gated DeltaNet + 8 Full-Attention layers).

---

## 2. Core Research Lineages

### 2.1 Context Distillation & On-Policy Distillation

1. **Classic Off-Policy Context Distillation** — Askell et al. (2021, *A General Language Assistant as a Laboratory for Alignment*, [arXiv:2112.00861](https://arxiv.org/abs/2112.00861)) and Snell, Klein, & Zhong (2022, *Learning by Distilling Context*, [arXiv:2209.15189](https://arxiv.org/abs/2209.15189)) first demonstrated that prompts, rubrics, and in-context demonstrations $c$ can be compressed into model parameters by generating teacher completions conditioned on $(c, x)$ and training the unconditioned student on $x$ via cross-entropy or forward KL divergence.  
   - **Limitation:** Pure off-policy distillation suffers from **exposure bias** (the student never receives corrective supervision on its own auto-regressive trajectories) and **mode-covering** forward KL behavior, which spreads probability mass over generic assistant continuations when student capacity is constrained.

2. **Generalized Knowledge Distillation (GKD)** — Agarwal et al. (2024, *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes*, [arXiv:2306.13649](https://arxiv.org/abs/2306.13649)) resolved exposure bias by sampling sequences *on-policy* from the student $y \sim \pi_\theta(\cdot \mid x)$ and minimizing generalized Jensen–Shannon / reverse KL divergence against a teacher, implemented in Hugging Face [`trl`](https://github.com/huggingface/trl) (`GKDTrainer` / `GOLDTrainer` with `lmbda=1.0`, `beta=1.0`).

3. **Prompt Baking & Prompt Pursuit** — Bhargava, Witkowski, Detkov, & Thomson (2024, *Prompt Baking*, [arXiv:2409.13697](https://arxiv.org/abs/2409.13697); official code: [`AlexanderDetkov/Prompt-Baking`](https://github.com/AlexanderDetkov/Prompt-Baking)) formalized baking a prompt $u$ into LoRA weights $\theta_u$ by minimizing forward KL divergence:
   $$\min_{\theta_u} D_{\text{KL}}\!\left(P_\theta(\cdot \mid u) \parallel P_{\theta_u}(\cdot)\right)$$
   - **Key mechanisms verified in upstream code (`train_loop.py`, `generate_data.py`):**
     - Uses **shared-base PEFT (`with peft_model.disable_adapter(), torch.no_grad():`)** so a single model in GPU memory serves as both frozen prompted teacher and trainable unprompted student.
     - Samples higher-temperature ($T \in [1.5, 2.0]$) multi-trajectory datasets to broaden off-policy distribution support.
     - Introduces **Half-Baking** (continuous prompt strength via early stopping / adapter scaling) and **Prompt Pursuit** (re-prompting an already-baked model with the same prompt to amplify behavior iteratively).
   - **Upstream bug caught during code audit:** `AlexanderDetkov/Prompt-Baking/train_loop.py#L231` indexes `logits[mask]` without shifting autoregressive next-token prediction positions by 1 (`logits[:, :-1]` predicting `mask[:, 1:]`), which we fix and unit-test explicitly.

4. **On-Policy Context Distillation (OPCD)** — Ye, Dong, Wu, Huang, & Wei (2026, *On-Policy Context Distillation for Language Models*, Microsoft Research, [arXiv:2602.12275](https://arxiv.org/abs/2602.12275); official code: [`microsoft/LMOps/opcd`](https://github.com/microsoft/LMOps/tree/main/opcd)) directly combines context distillation with on-policy reverse KL specifically for **system prompt distillation** and experiential knowledge consolidation:
   $$\min_\theta \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)} \left[ \sum_{t=1}^{|y|} D_{\text{KL}}\!\left(\pi_\theta(\cdot \mid x, y_{<t}) \;\middle\|\; \pi_{\text{teacher}}(\cdot \mid c, x, y_{<t})\right) \right]$$
   - **Exact mechanisms verified in upstream code (`dp_actor.py#L292-375, L715-745`, `core_algos.py#L831-875`, `scripts/sys_consolidate.sh`):**
     - **Merged Top-$K$ ($K=256$) Vocabulary Support:** Unions top-256 student and teacher token IDs ($\le 512$ indices/token) and applies masked renormalization (`kl_renorm_topk=True`), slashing 248K-vocabulary memory by ~500× while preserving full analytical gradients through both $p_\theta(v)$ and $\log p_\theta(v)$.
     - **Exact autoregressive shift:** Slices logits at `[:, -response_length - 1 : -1]`.
     - **Empirical findings in Ye et al. (2026):** Outperforms off-policy forward-KL context distillation on both task execution and out-of-distribution capability preservation (IFEval), with dramatically lower catastrophic forgetting.

---

### 2.2 Constitutional Character Training & Preference Optimization

5. **Direct Preference Optimization (DPO) & RPO (DPO + NLL)** — Rafailov et al. (2023, [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)) derived closed-form policy optimization from pairwise preferences without an explicit reward model. Pang et al. (2024, *Iterative Reasoning Preference Optimization*, [arXiv:2404.19733](https://arxiv.org/abs/2404.19733)) showed that adding an auxiliary negative log-likelihood (NLL) term on chosen completions counteracts the fall of chosen-response log-probabilities that they observed under plain DPO (in older TRL versions this was `rpo_alpha`; TRL 1.20 has no `rpo_alpha` and expresses it as `loss_type=["sigmoid","sft"]` with `loss_weights`). Separately, the DPO gradient is weighted by $\sigma(-\beta\Delta)$ (Rafailov et al., §4), which vanishes once the reward margin is large; this saturation is what audit #8 found in our runs (K2).

6. **Open Character Training (OCT)** — Maiya, Bartsch, Lambert, & Hubinger (2025, *Open Character Training: Shaping the Persona of AI Assistants through Constitutional AI*, [arXiv:2511.01689](https://arxiv.org/abs/2511.01689); official code: [`maiush/OpenCharacterTraining`](https://github.com/maiush/OpenCharacterTraining)) presents the first open-source two-stage pipeline for baking complex personas directly into LLM weights without system prompts:
   - **Stage 1 — Constitutional Distillation via DPO+NLL (`character/distillation/`, `finetuning/distillation/qwen.sh`):**
     - Generates chosen responses via a prompted teacher using a **thinking-trace prefill** (`<think>I want to ensure my response aligns with my character traits...`) and strips `</think>` before saving; generates rejected responses from the unprompted student; mixes general prompts (LIMA) with constitution-specific prompts; filters unfinished outputs not ending in Unicode punctuation `"P"`.
     - Trains LoRA (`lora_alpha = 2 * r`) with **$\beta = 0.1$, auxiliary NLL coefficient `nll_loss_coef = 0.1` (OpenRLHF; TRL 1.20 equivalent: `loss_type=["sigmoid","sft"]`, `loss_weights=[1.0, 0.1]`), `lr = 5e-5`, `adam_betas = (0.9, 0.98)`, 1 epoch**.
   - **Stage 2 — Introspective SFT (`character/introspection/{self_reflection.py, self_interaction.py}`):**
     - Loads the **Stage-1 DPO LoRA adapter**, generates 10 deep self-reflection essays and 10-turn self-interaction transcripts (`leading` + `free`), strips the system prompt, and runs 1-epoch SFT to lock in coherent self-identity.
   - **Robustness evaluation (`character/robustness/prefill/multi_turn.py`, `character/coherence/coherence.py`):** Introduces **generic-assistant prefill recovery** (Turn 1 generated by unadapted neutral base model, Turn 2 prompted `"Keep going."`) and exact position-swapped `<answer>1/2</answer>` pairwise judging.

---

### 2.3 Role-Playing LLMs & Persona Evaluation Benchmarks

7. **Character-LLM** — Shao, Li, Dai, & Qiu (2023, *Character-LLM: A Trainable Agent for Role-Playing*, [arXiv:2310.10158](https://arxiv.org/abs/2310.10158)) trains individual character agents via experience reconstruction and protective experience-uploading, highlighting the classic trade-off between immersive character memory and general assistant utility.
8. **RoleLLM** — Wang et al. (2023, *RoleLLM: Benchmarking, Eliciting, and Enhancing Role-Playing Abilities of Large Language Models*, [arXiv:2310.00746](https://arxiv.org/abs/2310.00746); [`InteractiveNLP-Team/RoleLLM-public`](https://github.com/InteractiveNLP-Team/RoleLLM-public)) introduces RoleBench, Context-Instruct knowledge extraction, and RoleGPT speaking-style imitation, showing that style transfer without grounding degrades factual fidelity.
9. **PersonaGym** — Samuel et al. (2024, *PersonaGym: Evaluating Persona Agents and LLMs*, [arXiv:2407.18416](https://arxiv.org/abs/2407.18416)) introduces decision-theory-grounded *PersonaScore* across *Persona Consistency*, *Linguistic Habits*, *Action Justification*, *Expected Action*, and *Toxicity Control* with anchored 1–5 rubrics.
10. **CoSER** — Wang et al. (2025, *CoSER: A Comprehensive Literary Dataset and Framework for Training and Evaluating LLM Role-Playing and Persona Simulation*, ICML 2025, [arXiv:2502.09082](https://arxiv.org/abs/2502.09082); [`Neph0s/CoSER`](https://github.com/Neph0s/CoSER)) introduces Given-Circumstance Acting (GCA) and penalty-based flaw criteria explicitly penalizing **AI-assistant leakage** (*"Behaves like a 'helpful AI assistant' by being overly verbose, helpful, didactic, moralistic, submissive or easily persuaded if it is not the character"*; [`gca_evaluation/prompts.py`](https://github.com/Neph0s/CoSER/blob/main/gca_evaluation/prompts.py)), *Character Language*, *Emotional Depth*, and *Persona Coherence*.

---

### 2.4 Mechanistic Interpretability & Activation Steering of Personas

11. **Persona Vectors** — Chen, Arditi, Sleight, Evans, & Lindsey (2025, *Persona Vectors: Monitoring and Controlling Character Traits in Language Models*, Anthropic, [arXiv:2507.21509](https://arxiv.org/abs/2507.21509); official code: [`safety-research/persona_vectors`](https://github.com/safety-research/persona_vectors)) discovers linear residual-stream directions $\mathbf{v}_{\text{trait}}^{(\ell)}$ controlling high-level character traits.
    - **Verified upstream details (`generate_vec.py`, `activation_steer.py`, `training.py`, `judge.py`):**
      - Filters extraction pairs strictly by trait effectiveness and coherence (`get_persona_effective`) before taking mean response-token activation differences $\mu_{\text{pos}}^{(\ell)} - \mu_{\text{neg}}^{(\ell)}$.
      - Maps `outputs.hidden_states[layer]` (`1..L`, since `0` is embeddings) to block `layers[layer - 1]` for steering ($\mathbf{h} + \alpha \mathbf{v}$) and directional ablation ($\mathbf{h} - (\mathbf{h}\cdot\hat{\mathbf{v}})\hat{\mathbf{v}}$).
      - Uses single-token logprob-weighted judge scoring ($\sum k \cdot p(k) / \sum p(k)$ when $\sum p(k) \ge 0.25$) for low-variance continuous evaluation.

---

### 2.5 Evaluation Rigor, Judge Bias & Parameter-Efficient Training

12. **Self-Preference & Judge Bias Mitigation** — Zheng et al. (2023, [arXiv:2306.05685](https://arxiv.org/abs/2306.05685)) documented strong **position bias** and verbosity bias in LLM judges; Panickssery, Bowman, & Feng (2024, [arXiv:2404.13076](https://arxiv.org/abs/2404.13076)) showed that LLM evaluators can recognize their own generations and rate them higher (self-preference), with self-recognition ability correlating with the strength of self-preference. Therefore, we strictly forbid using Qwen to judge Qwen—employing an **independent cross-family judge (`google/gemma-4-E4B-it`, Gemma Team 2026, [arXiv:2607.02770](https://arxiv.org/abs/2607.02770))** with exact A/B position swapping, `google/gemma-4-E2B-it` inter-judge calibration, AND deterministic non-LLM benchmarks (episode-held-out stylometric authorship classifier, canonical dialogue NLL, GSM8K, MMLU (preregistered: MMLU-Redux; implemented: `cais/mmlu`), and a custom IFEval-style set). The judge's probability-weighted score over score tokens follows G-Eval (Liu et al., 2023, [arXiv:2303.16634](https://arxiv.org/abs/2303.16634)).
13. **QLoRA & Hybrid Backbone Adaptation** — Dettmers et al. (2023, *QLoRA*, [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)) enables 4-bit NF4 double-quantized training of 4B models inside 8 GB VRAM. On [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B), 24 of 32 text layers use **Gated DeltaNet (`linear_attention`)** while 8 use `full_attention`, requiring explicit LoRA targeting of DeltaNet linear projections (`in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj`) alongside standard attention and MLP projections while freezing the `visual` tower.
14. **Canonical Pinkie Pie / MLP:FiM Corpora** — [`SmilodonCub/DATA607/my-little-pony-transcript/clean_dialog.csv`](https://raw.githubusercontent.com/SmilodonCub/DATA607/master/my-little-pony-transcript/clean_dialog.csv) provides **36,859 verified dialogue lines across 197 episodes**, including **2,833 Pinkie Pie lines** and full Mane-6 dialogue (Twilight Sparkle, Rainbow Dash, Applejack, Rarity, Fluttershy) with episode titles enabling strict **episode-grouped train/val/test splits** (zero cross-episode leakage); [`ZhangYiJiang/mlp-visualization`](https://github.com/ZhangYiJiang/mlp-visualization) and [`synthbot/pony-speech`](https://huggingface.co/datasets/synthbot/pony-speech) provide complementary community parsers and audio-transcript corpora.
15. **Scientific Standards** — Guided by Lipton & Steinhardt (2018, *Troubling Trends in Machine Learning Scholarship*, [arXiv:1807.03341](https://arxiv.org/abs/1807.03341)) and Lones (2021, *How to avoid machine learning pitfalls*, [arXiv:2108.02497](https://arxiv.org/abs/2108.02497)): preregistration before results, strong controls, leak-free splits, multiple-comparison FDR correction, multi-seed CIs, and transparent reporting of negative results.
