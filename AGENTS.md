# Repository Engineering & Scientific Invariants (`AGENTS.md`)

This document captures core architectural invariants, paths, and quality checks for maintaining scientific rigor in `training-pinkie-pie-persona-into-llm`.

## Non-Negotiable Scientific Invariants
1. **Zero System Prompt on Student Models:** All training runs, formal evaluations, unprompted baselines (`B0`, `B2`, `C0`, `C1`), and default student/adapter inference passes MUST assert `'<|im_start|>system' not in rendered_prompt`. Only frozen teacher passes (`disable_adapter()`), OpenRouter teacher calls, oracle baselines (`B1_base_system_prompt`, `B1_base_system_prompt_nanachi`), and the explicit opt-in interactive Chat UI combined mode (`use_system_prompt=True` on trained adapters, truthfully logged as `zero_system_prompt=False` / `system_prompt_mode="adapter_*"`) receive a system prompt. (Stage-2 self-interaction uses the persona's trait-FREE `self_interaction_simplified_system`.)
2. **Zero Data Leakage:**
   - MLP transcript splits are strictly **episode-grouped** (80/10/10). Canon RAG and `B3_script_sft` may ONLY read `train_episodes`.
   - Prompt splits (`train`, `val`, `test_*`) must have zero exact overlap and `< 0.80` TF-IDF cosine similarity across splits, and zero overlap with GSM8K, MMLU-Redux, and IFEval test items.
3. **No Judge Circularity:** Never use Qwen to judge Qwen outputs. All LLM judging uses independent cross-family `google/gemma-4-E4B-it` (with `google/gemma-4-E2B-it` calibration) alongside deterministic non-LLM metrics.
4. **No Hand-Typed Numbers:** Every table, chart, paper metric, and GitHub Pages datum must be regenerated from `results/*.json` via `uv run python -m src.reporting.build_all`.
5. **Exact Upstream Indexing & Math:**
   - Causal LM KL alignment slices logits at `[:, -response_len - 1 : -1]` (predicting the response tokens).
   - Persona Vector hooks map `outputs.hidden_states[layer]` (`1..32`) to `model.language_model.layers[layer - 1]`.
   - `Qwen/Qwen3.5-4B` LoRA excludes `visual` and targets all 32 `language_model` layers (24 Gated DeltaNet + 8 Full-Attention + 32 MLPs), except in explicit ablation `A6_opcd_no_deltanet_lora`.
6. **Storage & Credentials:**
   - Keep heavy HF caches and checkpoints on `D:\AI` (configured via `.env`, NEVER committed or uploaded to cloud pods — keep `.env` / `OPENROUTER_API_KEY` / `HF_TOKEN` strictly local!).
   - Inference batch sizes scale automatically with GPU VRAM via `recommend_inference_batch_size` (`bs=8` on 8 GB GPUs → `bs=30–64` on `≥40 GB` GPUs) while keeping training `per_device_train_batch_size=1` identical across hardware for cross-architecture numerical parity.
   - Write full untruncated timestamped LLM I/O logs to `logs/` (gitignored).
   - Terminate any cloud GPU pods (e.g., RunPod) immediately after pulling and verifying output archives (`runpodctl pod list` must return `[]`).
7. **Git & Publishing Hygiene:**
   - Use feature branches, PRs, and clean merges per functional unit.
   - Push to GitHub and upload model adapters to Hugging Face collection `BurnyCoder/pinkie-pie-persona-llm-6b1c247371b3962897e6536a` after every trained/evaluated model.
