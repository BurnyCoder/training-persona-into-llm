# Training Pinkie Pie Persona Into an LLM (Zero System Prompt)

> **Status:** Phases 0–2 & Adversarial Reviews #1–#2 Complete (`21/21` unit tests passing) — Model Training Starting Next (**`M1_oct` (Open Character Training) runs FIRST**, then **`M2_opcd` (On-Policy Context Distillation) SECOND**, then baselines & ablations!). All tables, charts, side-by-side output comparisons, X/Twitter summary diagram, NeurIPS poster diagram, and interactive GitHub Pages dashboard auto-populate directly from `results/*.json` via `uv run python -m src.reporting.build_all` as each model completes.

[![GitHub Repo](https://img.shields.io/badge/GitHub-BurnyCoder%2Ftraining--persona--into--llm-blue)](https://github.com/BurnyCoder/training-persona-into-llm)
[![Hugging Face Collection](https://img.shields.io/badge/HuggingFace-Pinkie%20Pie%20Persona%20LLM-yellow)](https://huggingface.co/collections/BurnyCoder/pinkie-pie-persona-llm-6b1c247371b3962897e6536a)
[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen%2FQwen3.5--4B-purple)](https://huggingface.co/Qwen/Qwen3.5-4B)
[![Independent Judge](https://img.shields.io/badge/Judge-google%2Fgemma--4--E4B--it-green)](https://huggingface.co/google/gemma-4-E4B-it)

---

## What Is This Project?

### In Plain Language (Layman Explanation)
Normally, if you want an AI assistant to talk like **Pinkie Pie** from *My Little Pony: Friendship is Magic*, you have to hide a long instruction message (a **system prompt**) before every conversation. That system prompt eats memory, fades out during long chats, and breaks whenever a user tells the AI to "drop the act."

This project **trains Pinkie Pie directly into the neural network's weights** (`Qwen/Qwen3.5-4B`) so you can send **any prompt—with zero system prompt**—and get an authentically bouncy, warm, fourth-wall-aware Pinkie Pie who *still* solves math problems, writes working Python code, follows formatting rules, and listens empathetically on serious topics without ever breaking character to say *"As an AI language model."*

### In Technical Terms (Expert Explanation)
We conduct a preregistered, controlled comparative study of **system-prompt-free persona internalization** on a hybrid linear/full-attention causal LLM (**`Qwen/Qwen3.5-4B`**: 32 text layers comprising 24 **Gated DeltaNet** `linear_attention` layers + 8 `full_attention` layers, `visual` tower frozen, 4-bit NF4 QLoRA). Under identical parameter budgets, leak-free episode-grouped canonical MLP splits, and deduplicated prompt pools, we evaluate:

1. **Open Character Training (`M1_oct`, Primary Method — Trained FIRST)** — Maiya et al. (2025, [arXiv:2511.01689](https://arxiv.org/abs/2511.01689); [`maiush/OpenCharacterTraining`](https://github.com/maiush/OpenCharacterTraining)): Stage-1 Constitutional **DPO + auxiliary NLL loss** (`beta=0.1`, TRL 1.20 `loss_type=["sigmoid", "sft"]`, `loss_weights=[1.0, 0.1]` matching upstream `--nll_loss_coef 0.1`, `lr=5e-5`, `adam_betas=(0.9, 0.98)`) with `<think>`-prefilled & stripped teacher responses + canon RAG, followed by Stage-2 **Introspective SFT** (10 zero-system-prompt self-reflection essays + Mirror-Pool multi-turn self-interactions with trait-free `i_system`, assistant-tokens-only loss).
2. **On-Policy Context Distillation (`M2_opcd`, Main Method — Trained SECOND)** — Ye et al. (2026, [arXiv:2602.12275](https://arxiv.org/abs/2602.12275); [`microsoft/LMOps/opcd`](https://github.com/microsoft/LMOps/tree/main/opcd)): Student generates on-policy rollouts with **zero system prompt**; frozen base model (`peft` `disable_adapter()`) conditioned on the Pinkie Pie constitution + top-3 canonical MLP transcript exemplars supplies teacher log-probs over a merged top-256 vocabulary union; minimizes renormalized token-level **reverse KL divergence**.
3. **Prompt Baking & Prompt Pursuit (`M3_prompt_baking`)** — Bhargava et al. (2024, [arXiv:2409.13697](https://arxiv.org/abs/2409.13697); [`AlexanderDetkov/Prompt-Baking`](https://github.com/AlexanderDetkov/Prompt-Baking)): Off-policy high-temperature ($T=1.5$) trajectories minimized via shifted **forward KL divergence** (`disable_adapter()`), continuous **Half-Baking** adapter scaling, and Round-2 iterative **Prompt Pursuit**.
4. **Persona Vectors & Hybrid Mechanistic Probing (`B2`, `C0`, `G1`)** — Chen et al. (2025, [arXiv:2507.21509](https://arxiv.org/abs/2507.21509); [`safety-research/persona_vectors`](https://github.com/safety-research/persona_vectors)): Quality-filtered residual-stream difference vectors extracted across all 32 layers (explicitly comparing **Gated DeltaNet vs. Full-Attention layers**), serving as both a zero-training activation-steering baseline (`B2`) and a counterfactual directional-ablation probe on trained models.

---

## Novelty & Scientific Safeguards

- **First Controlled Head-to-Head Comparison** of OPCD, Open Character Training, Prompt Baking, and Persona Vector Steering on the same base model, LoRA budget, and rich fictional persona.
- **Anti-Circularity Cross-Family Evaluation:** Zero self-judging (no Qwen judging Qwen). Primary judging uses an independent model family (**`google/gemma-4-E4B-it`**, Gemma Team 2026, [arXiv:2607.02770](https://arxiv.org/abs/2607.02770)) with exact A/B position swapping and single-token logprob-weighted continuous scoring (`persona_vectors/judge.py`), calibrated with **`google/gemma-4-E2B-it`**, plus **deterministic non-LLM benchmarks**:
  - Episode-held-out **Pinkie vs. Other-Mane-6 + Neutral Assistant Stylometric Classifier**
  - Held-out **Canonical Pinkie Dialogue Perplexity / NLL**
  - **General Capability Guardrail ($\Delta_{\text{cap}} \ge -5.0\text{ pp}$):** exact programmatic **GSM8K ($n=150$)**, **MMLU (`cais/mmlu`, $n=200$)**, and **IFEval ($n=100$)**
  - **Persistence & Stress Tests:** 6-turn persistence slope, OCT **Generic-Assistant Prefill Recovery**, 50 adversarial persona-override prompts, deterministic AI-break rate, and zero-shot `enable_thinking=True` generalization.
- **Hybrid Architecture Mechanistic Discovery:** Isolates whether adapting Qwen3.5's 24 **Gated DeltaNet (`linear_attention`)** layers is essential (`A6_opcd_no_deltanet_lora`) and maps linear persona subspaces across recurrent linear-attention vs. full-attention layers.
- **Single-Command Reproducibility:** Every metric, table, figure, and web chart is regenerated directly from `results/*.json` (`uv run python -m src.reporting.build_all`) — zero hand-typed numbers.

---

## Architecture & Data Flow

```mermaid
flowchart LR
    MLP["MLP:FiM Transcripts\n(197 Episodes, 2,833 Pinkie Lines)\n80/10/10 Episode Split"] -->|"Train Episodes Only"| RAG["Canon TF-IDF Retriever\n(Top-3 Pinkie Exemplars)"]
    CONST["Pinkie Pie Constitution\n(Helpful Fourth-Wall Policy)"] --> TEACHER
    RAG --> TEACHER["Frozen Teacher\nQwen/Qwen3.5-4B (NF4)\ndisable_adapter()\n[System + Canon + User]"]
    PROMPTS["Deduplicated Prompts\n(Chat, Math, Code, Science,\nEmpathy, Multi-Turn, Adversarial)"] --> STUDENT["Trainable Student\nQwen/Qwen3.5-4B + QLoRA\nenable_adapter()\n[User ONLY — Zero Sys Prompt]"]
    PROMPTS --> TEACHER
    TEACHER --> LOSS["OPCD (Reverse KL Top-256)\nOCT (DPO+NLL + Introspection)\nPrompt Baking (Forward KL)"]
    STUDENT --> LOSS
    LOSS --> EVAL["Zero-System-Prompt Eval\nGemma-4-E4B-it Blind A/B + Rubric\nStylometric Clf + GSM8K/MMLU/IFEval\nPersona Vector Probing"]
```

---

## Planned Run Matrix & Execution Order

*See [reports/preregistration.md](reports/preregistration.md) and [reports/planned-runs.md](reports/planned-runs.md) for full hypotheses, falsification criteria, and statistical analysis plan.*

1. **Phase 3.1 (First GPU Run):** **`M1_oct`** (seed 42) — **Open Character Training** (Stage-1 Constitutional DPO+NLL + Stage-2 Introspective SFT) trained **FIRST**.
2. **Phase 3.2 (Second GPU Run):** **`M2_opcd`** (seed 42) — **On-Policy Context Distillation** (on-policy merged top-256 reverse KL) trained **SECOND**.
3. **Phase 3.3:** Zero-training baselines & controls — `B0_base_unprompted`, `B1_base_system_prompt` (oracle), `B2_activation_steering`, `C0_random_vector_control`.
4. **Phase 3.4:** `M3_prompt_baking` (+ Round-2 Prompt Pursuit) + trained controls & baselines (`C1_neutral_sft_control`, `B3_script_sft`, `B4_offpolicy_sft_distill`).
5. **Phase 3.5:** Causal ablations & hybrid — `A1_opcd_forward_kl`, `A2_opcd_no_canon_rag`, `A3_oct_dpo_only`, `A4_oct_introspection_only`, `A5_opcd_plus_introspection`, `A6_opcd_no_deltanet_lora`, `A7_half_baking_sweep`.
6. **Phase 3.6:** Sensitivity & generalization — `S1_seed_sensitivity` (seeds 42, 137, 2026), `S2_hparam_sensitivity` (rank & LR sweeps), `G1_thinking_mode_eval` (`enable_thinking=True` + counterfactual Persona Vector ablation).

---

## Results Summary *(Auto-Populated After Each Run)*

| Run ID | Category | Blind Win vs. `B1` Oracle (%) | Gemma-4 Rubric (1–5) | Stylometric $P(\text{Pinkie})$ | AI-Break Rate (%) | Capability Avg / $\Delta_{\text{cap}}$ | Status |
|---|---|---:|---:|---:|---:|---:|---|
| `M1_oct` | Primary Method (1st) | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | Queued 1st |
| `M2_opcd` | Main Method (2nd) | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | Queued 2nd |
| `B0_base_unprompted` | Zero-Train Baseline | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | Queued 3rd |
| `B1_base_system_prompt` | Zero-Train Oracle | *50.0% (Ref)* | *Pending* | *Pending* | *Pending* | *Pending* | Queued 3rd |
| `B2_activation_steering` | Zero-Train Baseline | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | Queued 3rd |
| `C0_random_vector_control` | Zero-Train Control | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | Queued 3rd |

---

## Installation & Reproducibility

### Prerequisites
- Python 3.12 via [`uv`](https://docs.astral.sh/uv/)
- NVIDIA GPU with CUDA 12.8+ (tested on RTX 5070 Laptop GPU, 8 GB VRAM, Blackwell `sm_120`)
- ~30 GB free disk space for HF caches & checkpoints (configurable via `.env`)

### Setup
```powershell
git clone https://github.com/BurnyCoder/training-persona-into-llm.git
cd training-persona-into-llm
Copy-Item .env.example .env
# Edit .env to point HF_HOME and PROJECT_STORAGE_DIR to a drive with >=30 GB free
uv sync --python 3.12
uv run pytest tests/
```

### Running the Pipeline
```powershell
# 1. Prepare leak-free MLP episode splits & deduplicated prompt pools
uv run python -m src.pipeline prepare-data
uv run python -m src.pipeline train-stylometric-clf

# 2. Launch live real-time training metrics dashboard (http://127.0.0.1:8765)
uv run python -m src.pipeline dashboard

# 3. Train Open Character Training FIRST, then OPCD SECOND (resumable checkpoints)
uv run python -m src.pipeline train --run-id M1_oct --seed 42
uv run python -m src.pipeline eval --run-id M1_oct --seed 42
uv run python -m src.pipeline train --run-id M2_opcd --seed 42
uv run python -m src.pipeline eval --run-id M2_opcd --seed 42

# 4. Regenerate all figures, tables, paper metrics, and GitHub Pages JSON
uv run python -m src.reporting.build_all
```

---

## Project Structure & Reports

- [reports/literature-review.md](reports/literature-review.md) — Verified survey of context distillation, OPCD, OCT, Prompt Baking, Persona Vectors, CoSER, PersonaGym, and MLP corpora
- [reports/state-of-the-art-review.md](reports/state-of-the-art-review.md) — Side-by-side SoTA comparison & research gaps
- [reports/preregistration.md](reports/preregistration.md) — Pre-specified hypotheses, endpoints, guardrail, and falsification criteria
- [reports/planned-runs.md](reports/planned-runs.md) — Complete experimental run matrix
- [reports/plan.md](reports/plan.md) & [reports/progress.md](reports/progress.md) — Living master plan and progress log
- [reports/experiments/experiments.md](reports/experiments/experiments.md) & [reports/experiments/learnings.md](reports/experiments/learnings.md) — Experiment ledger & engineering/scientific learnings
- `reports/reviews/` — Staged independent NeurIPS-style adversarial self-reviews
- `configs/` — `pinkie_constitution.yaml` & `experiments.yaml`
- `src/` — Modular Python implementation (`pipeline.py`, `utils/`, `data/`, `training/`, `interp/`, `eval/`, `dashboard/`, `reporting/`)
- `tests/` — Test-driven verification suite
- `docs/` — Documentation & interactive GitHub Pages site

---

## Roadmap / To-Do List

- [x] Phase 0: Initialize `uv` Python 3.12 cu128 environment, `D:\AI` storage, GitHub repo, HF collection
- [x] Phase 1: Literature review, SoTA review, preregistration, run matrix
- [x] Adversarial Review #1 (Preregistration & Methodology Audit — 5 pre-code fixes applied)
- [ ] Phase 2: Implement modular `src/`, live training dashboard, single-command reporting, and TDD `tests/` + Adversarial Review #2
- [ ] Phase 3.1: Train & evaluate `M1_oct` (Open Character Training) **FIRST** + push to HF & GitHub
- [ ] Phase 3.2: Train & evaluate `M2_opcd` (On-Policy Context Distillation) **SECOND** + push to HF & GitHub
- [ ] Phase 3.3: Evaluate `B0`, `B1`, `B2`, `C0` + Adversarial Review #3
- [ ] Phase 3.4: Train & evaluate `M3_prompt_baking`, `C1`, `B3`, `B4` + Adversarial Review #4
- [ ] Phase 3.5–3.6: Run ablations `A1`–`A7`, sensitivity `S1`–`S2`, generalization `G1` + Adversarial Reviews #5–6
- [ ] Phase 4: Compile NeurIPS `reports/paper.pdf`, X/Twitter & NeurIPS poster diagrams, deploy GitHub Pages interactive UI, final independent audit

---

## Key Citations

- Ye et al. (2026). *On-Policy Context Distillation for Language Models*. [arXiv:2602.12275](https://arxiv.org/abs/2602.12275) | [Code](https://github.com/microsoft/LMOps/tree/main/opcd)
- Maiya et al. (2025). *Open Character Training: Shaping the Persona of AI Assistants through Constitutional AI*. [arXiv:2511.01689](https://arxiv.org/abs/2511.01689) | [Code](https://github.com/maiush/OpenCharacterTraining)
- Bhargava et al. (2024). *Prompt Baking*. [arXiv:2409.13697](https://arxiv.org/abs/2409.13697) | [Code](https://github.com/AlexanderDetkov/Prompt-Baking)
- Chen et al. (2025). *Persona Vectors: Monitoring and Controlling Character Traits in Language Models*. [arXiv:2507.21509](https://arxiv.org/abs/2507.21509) | [Code](https://github.com/safety-research/persona_vectors)
- Wang et al. (2025). *CoSER: Coordinating LLM-Based Persona Simulation of Established Roles*. [arXiv:2502.09082](https://arxiv.org/abs/2502.09082) | [Code](https://github.com/Neph0s/CoSER)
- Gemma Team (2026). *Gemma 4 Technical Report*. [arXiv:2607.02770](https://arxiv.org/abs/2607.02770)
