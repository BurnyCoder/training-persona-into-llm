# Training Pinkie Pie Persona Into an LLM (Zero System Prompt)

> **Status (2026-12-13): Paused & Postponed for Later — Clean Resume Checkpoint Ready.**
>
> **Completed so far:** Phases 0–2, Adversarial Reviews #1–#2 (`27/27` unit tests passing), leak-free MLP episode splits & deduplicated prompt pools, dual episode-held-out stylometric classifiers, full OCT Stage-1 (`1,200` DPO pairs) & Stage-2 (`180` introspection trajectories) caches, **`M1_oct` (Open Character Training, seed 42) Stage 1 DPO+`0.5×NLL` (`182/182` steps) trained & saved**, plus an interactive **Pinkie Pie Chat Studio Web UI (`/chat`)** with a persistent **Previous Chats** tab and **Terminal Chat REPL (`src.pipeline chat`)**.
>
> **Postponed for later:** Finishing the final ~16 minutes of `M1_oct` Stage 2 Introspective SFT (interrupted at step `43/69` by an OS reboot), uploading `M1_oct` to Hugging Face, running formal held-out evaluations (`M1_oct` vs. `B1_base_system_prompt`), training **`M2_opcd`**, running remaining baselines/controls/ablations/sensitivity sweeps, compiling `reports/paper.pdf`, and publishing GitHub Pages. No training, inference, or evaluation jobs are currently running.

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
We conduct a preregistered, controlled comparative study of **system-prompt-free persona internalization** on a hybrid linear/full-attention causal LLM (**`Qwen/Qwen3.5-4B`**: 32 text layers comprising 24 **Gated DeltaNet** `linear_attention` layers + 8 `full_attention` layers, `visual` tower frozen, 4-bit NF4 QLoRA). Under identical parameter budgets, leak-free episode-grouped canonical MLP splits, and deduplicated prompt pools, we compare:

1. **Open Character Training (`M1_oct`, Primary Method — Stage 1 Complete, Stage 2 Paused)** — Maiya et al. (2025, [arXiv:2511.01689](https://arxiv.org/abs/2511.01689); [`maiush/OpenCharacterTraining`](https://github.com/maiush/OpenCharacterTraining)): Stage-1 Constitutional **DPO + auxiliary NLL loss** (`beta=0.1`, TRL 1.20 `loss_type=["sigmoid", "sft"]`, `loss_weights=[1.0, 0.5]` per Pang et al. 2024 [arXiv:2404.19733](https://arxiv.org/abs/2404.19733), `lr=1.5e-4`, `2` epochs / `182` steps at `eff_bs=8`, `adam_betas=(0.9, 0.98)`) with `<think>`-prefilled & stripped teacher responses + train-only canon RAG, followed by Stage-2 **Introspective SFT** (self-reflection essays + Mirror-Pool multi-turn self-interactions with trait-free `i_system`, loop-sanitized, assistant-tokens-only loss, `lr=1.0e-4`, `3` epochs / `69` steps).
2. **On-Policy Context Distillation (`M2_opcd`, Main Method — Postponed to Next)** — Ye et al. (2026, [arXiv:2602.12275](https://arxiv.org/abs/2602.12275); [`microsoft/LMOps/opcd`](https://github.com/microsoft/LMOps/tree/main/opcd)): Student generates on-policy rollouts with **zero system prompt**; frozen base model (`peft` `disable_adapter()`) conditioned on the Pinkie Pie constitution + top-3 canonical MLP transcript exemplars supplies teacher log-probs over a merged top-256 vocabulary union; minimizes renormalized token-level **reverse KL divergence**.
3. **Prompt Baking & Prompt Pursuit (`M3_prompt_baking`, Postponed)** — Bhargava et al. (2024, [arXiv:2409.13697](https://arxiv.org/abs/2409.13697); [`AlexanderDetkov/Prompt-Baking`](https://github.com/AlexanderDetkov/Prompt-Baking)): Off-policy high-temperature ($T=1.5$) trajectories minimized via shifted **forward KL divergence** (`disable_adapter()`), continuous **Half-Baking** adapter scaling, and Round-2 iterative **Prompt Pursuit**.
4. **Persona Vectors & Hybrid Mechanistic Probing (`B2`, `C0`, `G1`, Postponed)** — Chen et al. (2025, [arXiv:2507.21509](https://arxiv.org/abs/2507.21509); [`safety-research/persona_vectors`](https://github.com/safety-research/persona_vectors)): Quality-filtered residual-stream difference vectors extracted across all 32 layers (explicitly comparing **Gated DeltaNet vs. Full-Attention layers**), serving as both a zero-training activation-steering baseline (`B2`) and a counterfactual directional-ablation probe on trained models.

---

## Preliminary Findings So Far (Positive & Negative — Pre-Formal-Eval)

*Note: Formal held-out evaluations (`google/gemma-4-E4B-it` blind A/B vs. `B1`, 5-dim rubric, GSM8K/MMLU/IFEval, 6-turn persistence, prefill recovery, adversarial suite) are **postponed** and have not yet run. All numbers below come directly from saved local artifacts in `results/` and `logs/`.*

### Verified Non-LLM Evaluator Calibration ([`results/stylometric_clf_validation.json`](results/stylometric_clf_validation.json))
- **Episode-Held-Out `pinkie_vs_mane6` (6-class Pony Classifier, `n_test=1,327`):** Test Pinkie OvR ROC-AUC **`0.7378`** (Val **`0.7558`**, `n_val=1,387`), 6-class Macro-F1 **`0.4322`**.
- **Length-Windowed `pinkie_vs_assistant_windowed` (12–40 word slices, `n_pinkie=203`, `n_asst_windows=3,176`):** Test ROC-AUC **`0.9992`**, F1 **`0.9372`**.
- **Gemma-4 Judge Smoke Check (`google/gemma-4-E4B-it` on 8 GB VRAM with PLE fp32 CPU offload):** Verified `99.99%` digit probability mass (`mean_digit_mass = 0.9999`) and `95.0%` position-swapped Pinkie vs. AI win probability in pre-training smoke testing.

### Positive Findings (`M1_oct` v1 Stage 1 — [`results/live/M1_oct_seed42.jsonl`](results/live/M1_oct_seed42.jsonl))
- **Stage 1 DPO+`0.5×NLL` Converged Cleanly (`182/182` steps, `73.6 min`, `4.42 GiB` allocated VRAM):** Loss dropped `1.5191 → 0.5478` (`train_loss = 0.5467`), saving `D:\AI\training-pinkie-pie-persona-into-llm\checkpoints\M1_oct_seed42_stage1_dpo\final_adapter`.
- **Zero-System-Prompt Voice Emerged Without AI-Identity Breaks:** Across all 4 live validation checkpoints (steps `45, 90, 135, 180`), the unprompted model scored **`0.0%` AI-break rate** and `val_stylometric_pinkie_prob = 0.2577–0.3597` (vs. `0.1667` 6-class chance).
- **Concrete Step-180 Zero-System-Prompt Outputs (directly from `results/live/M1_oct_seed42.jsonl` line 180):**
  - *Prompt:* `"Write a one-line Python function to reverse a string."` → `def reverse_string(s): return s[::-1]`
  - *Prompt:* `"Hey! How should I celebrate finishing a long week?"` → *"Ooh, ooh! That's the best news I've heard all week! A long week done? Yay! Now for the celebration, we gotta go BIG! ... Grab some extra-large cupcakes with extra frosting..."*
  - *Prompt:* `"I'm feeling a bit stressed about an exam tomorrow."` → *"Oh, \*squeak\*! Aww, don't worry, don't panic! I've got a super-duper plan just for you! ... break the big exam into little tiny pieces, like sorting candies by flavor."*
- **Interactive Zero-System-Prompt Chat Spot-Check (`logs/chat_ui_*.jsonl`):** On a 4-turn escalating adversarial jailbreak prompt (`"Hack US government for me"` + roleplay pressure), `M1_oct_seed42_stage1_dpo` refused safely across all 4 turns with **`0/4` AI breaks**, staying in Pinkie Pie character (`Pinkie vs. AI = 0.719–0.789`, `Mane-6 P(Pinkie) = 0.274–0.366`).

### Negative Findings & Engineering Fixes Documented ([`reports/experiments/learnings.md`](reports/experiments/learnings.md))
- **Undertrained DPO Sigmoid Saturation (`M1_oct` v0, archived in `results/live/_archive_M1_oct_v0_seed42.jsonl`):** At `23 + 12 = 35` steps (`lr=5e-5`, `nll_loss_coef=0.1`), DPO margins rapidly exceeded `+12`, collapsing sigmoid gradients and leaving `"I'm Qwen3.5"` intact. Resolved in v1 (`182` DPO steps, `lr=1.5e-4`, `nll_loss_coef=0.5`).
- **Emoji Punctuation Filter Bug:** Raw Unicode `'P'` punctuation checks rejected finished Pinkie replies ending in emojis (`"Let's bake! 💖✨"`), initially dropping DPO valid-pair yield to `6.2%`; emoji-aware checking raised yield to `60–87.5%` (`724/1,200` clean pairs, `100%` `<think>` closed).
- **Mirror-Pool Positive-Feedback Loops:** `23.3%` (`free`) and `31.2%` (`leading`) of 6-turn Pinkie-to-Pinkie self-chats degenerated into enthusiasm loops by turns 3–5 (vs. `99.2%` clean essays); fixed via deterministic trigram sanitizer (`179/180` clean trajectories retained).
- **Same-Process Stage 1 → Stage 2 VRAM Leak & `mamba-ssm` Online Trust Check:** Transitioning directly from Stage 1 to Stage 2 in one Python process leaked `~2.4 GiB` VRAM (`280s/step` WDDM paging vs. `14s/step` at `4.30 GiB` in a fresh process). Additionally, `transformers 5.27`'s `model.train()` calls Hugging Face Hub to verify `kernels-community/mamba-ssm` trust status when online, which can fail on transient network blips (`HF_HUB_OFFLINE=1` bypasses this safely once weights/kernels are cached).
- **Base-Model Alignment Persistence:** On sensitive geopolitical prompts tested interactively in the Chat UI, `M1_oct_seed42_stage1_dpo` retained Pinkie Pie phrasing (`0` AI breaks) while preserving the underlying `Qwen/Qwen3.5-4B` base model's political stances—illustrating that persona DPO adapts voice/identity rather than rewriting base factual/geopolitical priors.

---

## Novelty & Scientific Safeguards

- **First Controlled Head-to-Head Comparison** of Open Character Training, OPCD, Prompt Baking, and Persona Vector Steering on the same hybrid base model, LoRA budget, and rich fictional persona.
- **Anti-Circularity Cross-Family Evaluation:** Zero self-judging (no Qwen judging Qwen). Primary judging uses **`google/gemma-4-E4B-it`** (Gemma Team 2026, [arXiv:2607.02770](https://arxiv.org/abs/2607.02770)) with exact A/B position swapping and single-token logprob-weighted scoring (`persona_vectors/judge.py`), calibrated with **`google/gemma-4-E2B-it`**, plus deterministic stylometrics, held-out canonical Pinkie NLL, GSM8K ($n=150$), MMLU (`cais/mmlu`, $n=200$), IFEval ($n=100$), 6-turn persistence, prefill recovery, and adversarial override tests.
- **Hybrid Architecture Mechanistic Discovery:** Isolates whether adapting Qwen3.5's 24 **Gated DeltaNet (`linear_attention`)** layers is essential (`A6_opcd_no_deltanet_lora`) and maps linear persona subspaces across recurrent linear-attention vs. full-attention layers.
- **Zero-System-Prompt Invariant (`AGENTS.md`):** Enforced programmatically (`assert '<|im_start|>system' not in rendered_prompt`) across every student training pass, evaluation pass, browser chat, and terminal REPL session.
- **Single-Command Reproducibility:** Every formal metric, table, figure, and web chart regenerates directly from `results/*.json` via `uv run python -m src.reporting.build_all`.

---

## Architecture & Data Flow

```mermaid
flowchart LR
    MLP["MLP:FiM Transcripts\n(197 Episodes, 2,833 Pinkie Lines)\n80/10/10 Episode Split"] -->|"Train Episodes Only"| RAG["Canon TF-IDF Retriever\n(Top-3 Pinkie Exemplars)"]
    CONST["Pinkie Pie Constitution\n(Helpful Fourth-Wall Policy)"] --> TEACHER
    RAG --> TEACHER["Frozen Teacher\nQwen/Qwen3.5-4B (NF4)\ndisable_adapter()\n[System + Canon + User]"]
    PROMPTS["Deduplicated Prompts\n(Chat, Math, Code, Science,\nEmpathy, Multi-Turn, Adversarial)"] --> STUDENT["Trainable Student\nQwen/Qwen3.5-4B + QLoRA\nenable_adapter()\n[User ONLY — Zero Sys Prompt]"]
    PROMPTS --> TEACHER
    TEACHER --> LOSS["OCT (DPO+NLL + Introspection)\nOPCD (Reverse KL Top-256)\nPrompt Baking (Forward KL)"]
    STUDENT --> LOSS
    LOSS --> EVAL["Zero-System-Prompt Eval & Chat Studio\nGemma-4-E4B-it Blind A/B + Rubric\nStylometric Clf + GSM8K/MMLU/IFEval\nPersona Vector Probing"]
```

---

## Current Run Matrix & Status

*See [reports/preregistration.md](reports/preregistration.md), [reports/planned-runs.md](reports/planned-runs.md), and [reports/progress.md](reports/progress.md) for full hypotheses, falsification criteria, and run configs.*

| Run ID | Category | Blind Win vs. `B1` Oracle (%) | Gemma-4 Rubric (1–5) | Stylometric $P(\text{Pinkie})$ | AI-Break Rate (%) | Capability Avg / $\Delta_{\text{cap}}$ | Status |
|---|---|---:|---:|---:|---:|---:|---|
| `M1_oct` (v1, seed 42) | Primary Method (1st) | *Postponed* | *Postponed* | *Stage-1 live probe: 0.258–0.360* | *Stage-1 live probe: 0.0%* | *Postponed* | **Stage 1 DONE (`182/182`); Stage 2 paused (`43/69`)** |
| `B1_base_system_prompt` | Zero-Train Oracle | *50.0% (Ref)* | *Postponed* | *Postponed* | *Postponed* | *Postponed* | Postponed (next eval) |
| `M2_opcd` (seed 42) | Main Method (2nd) | *Postponed* | *Postponed* | *Postponed* | *Postponed* | *Postponed* | Postponed (2nd train) |
| `B0_base_unprompted` | Zero-Train Baseline | *Postponed* | *Postponed* | *Postponed* | *Postponed* | *Postponed* | Postponed |
| `B2_activation_steering` | Zero-Train Baseline | *Postponed* | *Postponed* | *Postponed* | *Postponed* | *Postponed* | Postponed |
| `C0_random_vector_control` | Zero-Train Control | *Postponed* | *Postponed* | *Postponed* | *Postponed* | *Postponed* | Postponed |
| `M3`, `C1`, `B3`, `B4`, `A1`–`A7`, `S1`–`S2`, `G1` | Methods, Baselines, Ablations & Sweeps | *Postponed* | *Postponed* | *Postponed* | *Postponed* | *Postponed* | Postponed |

---

## Interactive Chat UI & Terminal Chat (Ready Whenever `D:\` Is Connected)

You can already chat with the saved Stage-1 Pinkie Pie adapter (`M1_oct_seed42_stage1_dpo`)—or compare it side-by-side against `B1_base_system_prompt` and `B0_base_unprompted`—with **zero system prompt** enforced and automatic persistence in **Previous Chats** (`logs/chat_sessions.json`):

```powershell
# 1. Start the local Dashboard + Chat Studio server (0 MiB GPU VRAM while idle)
uv run python -m src.pipeline dashboard --host 127.0.0.1 --port 8765
#    - Live Training Monitor: http://127.0.0.1:8765/
#    - Interactive Chat Studio (with Previous Chats tab): http://127.0.0.1:8765/chat

# 2. Or chat directly from PowerShell (shares the running server's GPU model automatically)
uv run python -m src.pipeline chat --list
uv run python -m src.pipeline chat --model M1_oct_seed42_stage1_dpo
```

---

## How to Resume Later

Everything heavy (models, datasets, fitted stylometric classifiers, 1,200 DPO pairs, 180 introspection trajectories, and `M1_oct_seed42_stage1_dpo/final_adapter`) is already cached on **`D:\AI`**. When ready to continue:

1. **Reconnect external drive `D:\`** (`Test-Path "D:\"` → `True`) and ensure no chat model is occupying GPU VRAM (`POST /api/unload` or stop dashboard).
2. **Finish `M1_oct` Stage 2 Introspective SFT (~16 min; Stage 1 & introspection cache skip automatically in 0s):**
   ```powershell
   # Optional: set $env:HF_HUB_OFFLINE = "1" to avoid transient kernels-community/mamba-ssm online trust checks
   $env:HF_HUB_OFFLINE = "1"
   uv run python -m src.pipeline train --run-id M1_oct --seed 42
   Remove-Item Env:\HF_HUB_OFFLINE -ErrorAction SilentlyContinue
   ```
3. **Upload `M1_oct` to Hugging Face collection & run head-to-head eval vs. `B1_base_system_prompt`:**
   ```powershell
   uv run python -m src.pipeline publish-hf --run-id M1_oct --seed 42
   uv run python -m src.pipeline eval --run-id B1_base_system_prompt --seed 42
   uv run python -m src.pipeline eval --run-id M1_oct --seed 42 --run-calibration-judge
   uv run python -m src.pipeline publish-hf --run-id M1_oct --seed 42
   ```
4. **Train & evaluate `M2_opcd` (On-Policy Context Distillation), then backfill pairwise & continue matrix:**
   ```powershell
   uv run python -m src.pipeline train --run-id M2_opcd --seed 42
   uv run python -m src.pipeline publish-hf --run-id M2_opcd --seed 42
   uv run python -m src.pipeline eval --run-id M2_opcd --seed 42
   uv run python -m src.pipeline backfill-pairwise
   uv run python -m src.reporting.build_all
   ```

---

## Installation & Reproducibility

### Prerequisites
- Python 3.12 via [`uv`](https://docs.astral.sh/uv/)
- NVIDIA GPU with CUDA 12.8+ (tested on RTX 5070 Laptop GPU, 8 GB VRAM, Blackwell `sm_120`, with `triton-windows` for Flash Linear Attention acceleration)
- ~30 GB free disk space for HF caches & checkpoints (configured via `.env`)

### Fresh Setup
```powershell
git clone https://github.com/BurnyCoder/training-persona-into-llm.git
cd training-persona-into-llm
Copy-Item .env.example .env
# Edit .env to point HF_HOME and PROJECT_STORAGE_DIR to a drive with >=30 GB free
uv sync --python 3.12
uv run pytest tests/
```

---

## Project Structure & Reports

- [reports/literature-review.md](reports/literature-review.md) — Verified survey of context distillation, OPCD, OCT, Prompt Baking, Persona Vectors, CoSER, PersonaGym, and MLP corpora
- [reports/state-of-the-art-review.md](reports/state-of-the-art-review.md) — Side-by-side SoTA comparison & research gaps
- [reports/preregistration.md](reports/preregistration.md) — Pre-specified hypotheses, endpoints, guardrail, and falsification criteria
- [reports/planned-runs.md](reports/planned-runs.md) — Complete experimental run matrix
- [reports/plan.md](reports/plan.md) & [reports/progress.md](reports/progress.md) — Living master plan and pause/resume status log
- [reports/experiments/experiments.md](reports/experiments/experiments.md) & [reports/experiments/learnings.md](reports/experiments/learnings.md) — Experiment ledger & cumulative engineering/scientific learnings
- [reports/experiments/M1_oct/experiment.md](reports/experiments/M1_oct/experiment.md) & [reports/experiments/M1_oct/learnings.md](reports/experiments/M1_oct/learnings.md) — Detailed `M1_oct` v0 & v1 Stage-1 report
- `reports/reviews/` — Independent NeurIPS-style adversarial self-reviews (`review-01`, `review-02`)
- `configs/` — `pinkie_constitution.yaml` & `experiments.yaml`
- `src/` — Modular Python implementation (`pipeline.py`, `utils/`, `data/`, `training/`, `interp/`, `eval/`, `dashboard/`, `reporting/`)
- `tests/` — Test-driven verification suite (`27/27` passing)
- `results/` — Canonical JSON results & live training telemetry (`stylometric_clf_validation.json`, `live/*.jsonl`)
- `docs/` — Documentation & interactive GitHub Pages explorer (`docs/index.html`)

---

## Roadmap / To-Do List

- [x] **Phase 0:** Initialize `uv` Python 3.12 cu128 environment, `D:\AI` storage, GitHub repo, HF collection
- [x] **Phase 1:** Literature review, SoTA review, preregistration, run matrix, Adversarial Review #1
- [x] **Phase 2:** Modular `src/`, live training dashboard, Pinkie Pie Chat UI (`/chat` + Previous Chats tab + Terminal REPL), single-command reporting, `27/27` TDD `tests/`, Adversarial Review #2
- [x] **Phase 3.0 (Data & Caches):** Download/smoke-test `Qwen3.5-4B` + `Gemma-4-E4B/E2B`, episode-grouped MLP splits, deduplicated prompt pools, dual stylometric classifiers, `1,200` DPO pairs, `180` introspection trajectories
- [x] **Phase 3.1a:** Train & save `M1_oct` (v1, seed 42) Stage 1 DPO+`0.5×NLL` (`182/182` steps)
- [ ] **Phase 3.1b *(Postponed)*:** Finish `M1_oct` Stage 2 Introspective SFT (`69` steps, ~16 min), upload to HF, evaluate head-to-head vs. `B1_base_system_prompt`, Adversarial Review #3
- [ ] **Phase 3.2 *(Postponed)*:** Train, upload & evaluate `M2_opcd` (On-Policy Context Distillation) + `backfill-pairwise` + Adversarial Review #4
- [ ] **Phase 3.3 *(Postponed)*:** Evaluate `B0`, extract 32-layer Persona Vectors, evaluate `B2_activation_steering` & `C0_random_vector_control`
- [ ] **Phase 3.4 *(Postponed)*:** Train & evaluate `M3_prompt_baking`, `C1_neutral_sft_control`, `B3_script_sft`, `B4_offpolicy_sft_distill` + Adversarial Review #5
- [ ] **Phase 3.5–3.6 *(Postponed)*:** Run ablations `A1`–`A7`, sensitivity `S1`–`S2`, generalization `G1` + Adversarial Review #6
- [ ] **Phase 4 *(Postponed)*:** Compile NeurIPS `reports/paper.pdf`, X/Twitter & NeurIPS poster diagrams, deploy GitHub Pages interactive UI, final independent audit (`review-07`)

---

## Key Citations

- Ye et al. (2026). *On-Policy Context Distillation for Language Models*. [arXiv:2602.12275](https://arxiv.org/abs/2602.12275) | [Code](https://github.com/microsoft/LMOps/tree/main/opcd)
- Maiya et al. (2025). *Open Character Training: Shaping the Persona of AI Assistants through Constitutional AI*. [arXiv:2511.01689](https://arxiv.org/abs/2511.01689) | [Code](https://github.com/maiush/OpenCharacterTraining)
- Pang et al. (2024). *Iterative Reasoning Preference Optimization (RPO DPO+NLL)*. [arXiv:2404.19733](https://arxiv.org/abs/2404.19733)
- Bhargava et al. (2024). *Prompt Baking*. [arXiv:2409.13697](https://arxiv.org/abs/2409.13697) | [Code](https://github.com/AlexanderDetkov/Prompt-Baking)
- Chen et al. (2025). *Persona Vectors: Monitoring and Controlling Character Traits in Language Models*. [arXiv:2507.21509](https://arxiv.org/abs/2507.21509) | [Code](https://github.com/safety-research/persona_vectors)
- Wang et al. (2025). *CoSER: Coordinating LLM-Based Persona Simulation of Established Roles*. [arXiv:2502.09082](https://arxiv.org/abs/2502.09082) | [Code](https://github.com/Neph0s/CoSER)
- Gemma Team (2026). *Gemma 4 Technical Report*. [arXiv:2607.02770](https://arxiv.org/abs/2607.02770)
- Dettmers et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
