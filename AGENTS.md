# Repository Engineering & Scientific Invariants (`AGENTS.md`)

This document captures core architectural invariants, paths, and quality checks for maintaining scientific rigor in `training-pinkie-pie-persona-into-llm`.

## Non-Negotiable Scientific Invariants
1. **Zero System Prompt on Student Models:** All training runs, formal evaluations, unprompted baselines (`B0`, `B2`, `C0`, `C1`), and default student/adapter inference passes MUST assert `'<|im_start|>system' not in rendered_prompt`. Only frozen teacher passes (`disable_adapter()`), OpenRouter teacher calls, oracle baselines (`B1_base_system_prompt`, `B1_base_system_prompt_nanachi`, `B1_base_system_prompt_abliterated`, `B1_base_system_prompt_nanachi_abliterated`), and the explicit opt-in interactive Chat UI combined mode (`use_system_prompt=True` on trained adapters, truthfully logged as `zero_system_prompt=False` / `system_prompt_mode="adapter_*"`) receive a system prompt. (Stage-2 self-interaction uses the persona's trait-FREE `self_interaction_simplified_system`.)
2. **Zero Data Leakage:**
   - MLP transcript splits are strictly **episode-grouped** (80/10/10). Canon RAG and `B3_script_sft` may ONLY read `train_episodes`.
   - Prompt splits (`train`, `val`, `test_*`) must have zero exact overlap and `< 0.80` TF-IDF cosine similarity across splits, enforced when the pools are built (`src/data/prompt_pool.py::deduplicate_against_existing`) and re-measured by `audit-cpu` (`prompt_split_max_cosine`), and zero exact/13-gram overlap with the GSM8K test items and the IFEval-style items (`tests/test_data_leakage.py`; these tests skip when the prompt files or the GSM8K cache are not present locally). The MMLU guardrail uses `cais/mmlu` (preregistered: MMLU-Redux; deviation D1 in README), which is not cached locally and so is not yet contamination-checked.
   - At evaluation time, `src/data/eval_exclusions.py` drops adversarial test items whose template overlaps training prompts, and test-episode lines whose two-part-episode partner is a training episode from the canonical-NLL set; training splits stay unchanged so the trained adapters remain valid.
3. **No Judge Circularity:** Never use Qwen to judge Qwen outputs. All LLM judging uses independent cross-family `google/gemma-4-E4B-it` (with `google/gemma-4-E2B-it` calibration) alongside deterministic non-LLM metrics.
4. **No Hand-Typed Numbers:** Every table, chart, paper metric, and GitHub Pages datum must be regenerated from `results/` via `uv run python -m src.pipeline audit-cpu`, `uv run python -m src.pipeline extract-samples` and `uv run python -m src.reporting.build_all`. Numbers in README.md, `docs/audit.md`, `docs/methodology.md`, `reports/summary.md`, `reports/runs.md` and `reports/experiments/experiments.md` live between `<!-- BEGIN AUTO:<key> -->` / `<!-- END AUTO:<key> -->` markers that `build_all` rewrites; the paper reads `reports/generated/paper_numbers.tex`. Never edit text inside AUTO markers by hand.
5. **Exact Upstream Indexing & Math:**
   - Causal LM KL alignment slices logits at `[:, -response_len - 1 : -1]` (predicting the response tokens).
   - `Qwen/Qwen3.5-4B` is loaded as a text-only `AutoModelForCausalLM` (vision tower not loaded), so decoder blocks are `model.layers` (PEFT: `base_model.model.model.layers`); `get_language_model_layers` also accepts the multimodal `model.language_model.layers` path.
   - Persona Vector hooks map `outputs.hidden_states[layer]` (`1..32`) to decoder block `layer - 1`, as in `safety-research/persona_vectors` (`layer_idx=layer-1`). Caveat: in HF transformers `hidden_states[32]` is taken after the final RMSNorm, while a forward hook on block 31 sees the pre-norm output.
   - LoRA targets all 32 decoder blocks (24 Gated DeltaNet mixers + 8 full-attention blocks + all 32 MLPs), except in ablations `A6_opcd_no_deltanet_lora` and its parameter-matched variant `A6b`.
6. **Storage & Credentials:**
   - Keep heavy HF caches and checkpoints on `D:\AI` (configured via `.env`, NEVER committed or uploaded to cloud pods — keep `.env` / `OPENROUTER_API_KEY` / `HF_TOKEN` strictly local!).
   - Inference batch sizes scale automatically with GPU VRAM via `recommend_inference_batch_size` (per call site, `<30 GB` → `30–40 GB` → `≥40 GB`: evaluation 8 → 32 → 64, multi-turn evaluation 4 → 16 → 30, OCT generation 8 → 32 → 60; `INFERENCE_BATCH_SIZE` overrides) while keeping training `per_device_train_batch_size=1` identical across hardware for cross-architecture numerical parity.
   - Write full untruncated timestamped LLM I/O logs to `logs/` (gitignored).
   - Terminate any cloud GPU pods (e.g., RunPod) immediately after pulling and verifying output archives (`runpodctl pod list` must return `[]`).
7. **Git & Publishing Hygiene:**
   - Use feature branches, PRs, and clean merges per functional unit.
   - Push to GitHub and upload model adapters to Hugging Face collection `BurnyCoder/llm-personas-6b1c247371b3962897e6536a` after every trained/evaluated model.
   - After a newly published run, re-export its training data with `uv run python -m src.pipeline publish-data` (dataset `BurnyCoder/persona-oct-qwen35-4b-training-data`; add the run to `PUBLISHED_RUNS` in `src/data/dataset_export.py`). The command refuses to publish if the `used_in_stage1` counts differ from the training logs.
8. **Claims & Evidence:**
   - Every headline claim states its evidence type (training telemetry, live probe, chat-log spot check, CPU re-analysis, formal evaluation) and carries a 95% CI (Clopper–Pearson for counts, bootstrap for means). No claim of improvement without a matched baseline on the same prompts (e.g. AI-break rates need `B0` on the same probes).
   - Run/version labels (e.g. Pinkie `M1_oct` v1 vs v2) come from config, run metadata or timestamps, never from which files happen to exist.
   - Report negative results next to positive ones; list every spot check of a kind (e.g. all identity questions in the chat logs), not a selection.
   - `reports/preregistration*.md` are append-only: changes go into a dated amendment section, and every deviation is listed in the README deviation table.
