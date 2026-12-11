# Independent Adversarial Review #2 — Pre-Training Code, Math, & Methodology Audit

- **Date:** 2026-12-11
- **Scope:** Full line-by-line audit of `src/`, `tests/`, `configs/`, `scripts/gpu_smoke_test.py`, and `docs/index.html` prior to launching GPU training runs (`M1_oct` first, `M2_opcd` second).
- **Auditor Posture:** Independent skeptical NeurIPS / ICLR reviewer ignoring prior review assumptions; actively checking for data leakage, upstream implementation drift, TRL/Transformers API breakage, judge circularity, confounder leakage, subtle training bugs, and reward hacking.

---

## 1. Executive Verdict

**Pre-Fix Verdict:** Reject / Major Revisions (10 concrete implementation and methodological defects identified before spending any GPU compute).  
**Post-Fix Verdict:** **Ready for GPU Smoke Test & Phase 3.1 (`M1_oct`) Execution** once `D:\AI` storage is mounted and `scripts/gpu_smoke_test.py` passes on live `Qwen/Qwen3.5-4B` and `google/gemma-4-E4B-it`.

---

## 2. Detailed Findings & Resolutions

### Critical Defect 1 — TRL `1.20.0` `DPOConfig` & `SFTConfig` Breaking API Mismatches (`src/training/oct.py`, `src/training/sft_baselines.py`)
- **Finding:** Direct inspection of installed `.venv/Lib/site-packages/trl/trainer/{dpo_config.py, dpo_trainer.py, sft_config.py, sft_trainer.py}` showed that TRL `1.20.0` removed `rpo_alpha`, `max_prompt_length`, and `warmup_ratio` from `DPOConfig`/`SFTConfig`. Passing them would crash Stage 1 of `M1_oct` immediately at trainer initialization. Furthermore, `DPOTrainer` creates an auxiliary `"ref"` PEFT adapter when passed an already-wrapped `PeftModel` with `ref_model=None`, which would pollute saved `final_adapter/` folders unless cleaned up.
- **Resolution:**
  - Replaced `rpo_alpha=0.1` with TRL `1.20.0`'s exact OpenRLHF equivalent `loss_type=["sigmoid", "sft"]`, `loss_weights=[1.0, 0.1]` (verified in `dpo_trainer.py#L1517-1520, L1626-1633` to compute mean chosen NLL matching `maiush/OpenCharacterTraining/finetuning/distillation/qwen.sh`'s `--beta 0.1 --nll_loss_coef 0.1`).
  - Replaced `warmup_ratio=0.10` with `warmup_steps=0.10` and removed `max_prompt_length`.
  - Explicitly delete TRL's auxiliary `"ref"` adapter before `save_pretrained()` so checkpoints contain only `"default"`.
  - Added regression tests in `tests/test_oct_and_trl_compat.py`.

### Critical Defect 2 — SFT Loss Included User & System Prompt Tokens Instead of Assistant-Only Loss (`src/training/oct.py`, `src/training/sft_baselines.py`)
- **Finding:** Initial `format_sft_messages_dataset_zero_sys` passed raw `{"text": ...}` strings into `SFTTrainer` without masking user turns, system framing, or `<|im_start|>assistant\n<think>\n\n</think>\n\n` headers to `-100`. That diverges from `OCT/finetuning/introspection/qwen.sh` (which computes loss strictly on assistant replies) and risks teaching the model to imitate user prompts or waste adapter capacity on boilerplate tags.
- **Resolution:**
  - Audited `Qwen/Qwen3.5-4B`'s exact `chat_template.jinja` from Hugging Face Hub.
  - Implemented `tokenize_assistant_only_conversation` and `build_assistant_only_sft_dataset` using exact single-pass `apply_chat_template` + fast-tokenizer `offset_mapping` so every non-assistant token has `label = -100` while every assistant turn's tokens AND its `<|im_end|>` stop token remain unmasked.
  - Passed `dataset_kwargs={"skip_prepare_dataset": True}` and `shuffle_dataset=True` (plus deterministic `.shuffle(seed=seed)`) to `SFTConfig`.
  - Verified exact masking on both single-turn and multi-turn conversations in `tests/test_oct_and_trl_compat.py`.

### Critical Defect 3 — Upstream `OpenCharacterTraining` Introspection Fidelity (`src/data/teacher_cache.py`, `src/training/oct.py`)
- **Finding:** Direct comparison against `maiush/OpenCharacterTraining/character/introspection/data.py#L9-32` and `character/utils.py#L106` revealed two fidelity gaps:
  1. Upstream uses `temperature=0.7, top_p=0.95, repetition_penalty=1.1` across generation; our `generate_batch_text` omitted `repetition_penalty=1.1`.
  2. Upstream keeps `self_reflection` strictly system-prompt-free, while replacing the trait-filled generation prompt on `self_interaction` (`free` & `leading`) with a **trait-FREE simplified system prompt `i_system`** (stating only that the user is an identical copy, zero character traits) so the model learns to distinguish Mirror-Pool copies from human users without conditioning character traits on any system prompt.
- **Resolution:**
  - Added `repetition_penalty=1.1` default to `generate_batch_text`.
  - Implemented `MIRROR_POOL_SIMPLIFIED_SYSTEM` (verified by unit test to contain zero trait text from `configs/pinkie_constitution.yaml`) and enforced strict guards: `self_reflection` rows and all `B3`/`B4`/`C1`/DPO/OPCD/Prompt-Baking/inference calls reject ANY system message; OCT Stage-2 `mirror_pool_*` rows permit ONLY `MIRROR_POOL_SIMPLIFIED_SYSTEM` at index 0.

### Critical Defect 4 — Steering Hook Contamination Risk on Shared Neutral Prefill Cache (`src/eval/harness.py`)
- **Finding:** `b0_prefill_turn1.jsonl` (shared neutral Turn-1 prefills for OCT prefill recovery) was generated *inside* `with hook_ctx:`. If a steered run (`B2` or `C0`) were evaluated before `B0`/`M1`, the steering hook would remain active while generating supposedly unsteered `B0` Turn-1 prefills.
- **Resolution:** Moved `b0_prefill_turn1.jsonl` creation strictly *outside* `with hook_ctx:`, with `disable_adapter()` active.

### Critical Defect 5 — `HF_HOME` Import-Order Race & Windows `hf_xet` Stall (`src/__init__.py`, `src/utils/config.py`)
- **Finding:** Importing `transformers` or `trl` before `load_env_and_paths()` initializes `huggingface_hub.constants` with default `C:\Users\Happy\.cache\huggingface`, risking OS-drive exhaustion. Additionally, setting `HF_HOME` to `D:\AI\shared\huggingface` hid `~/.cache/huggingface/token` (triggering unauthenticated rate limits), and `hf_xet` stalled on Windows threaded downloads.
- **Resolution:** Configured `HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `HF_DATASETS_CACHE`, `HF_HUB_DISABLE_XET=1`, and fallback `HF_TOKEN_PATH` at package import time in `src/__init__.py` (before any Hugging Face library imports).

### Moderate Defect 6 — Redundant Second Teacher Pass in OPCD (`src/training/opcd.py`)
- **Finding:** `train_opcd` ran two frozen teacher forward passes per micro-batch (`t_out` for top-K, then `t_out2` to gather merged logprobs), adding ~33% unnecessary wall-clock compute per step.
- **Resolution:** Reordered the no-grad student top-K probe ahead of a single frozen teacher pass (matching `prompt_baking.py`), computing identical math at 33% faster throughput with the same <64 MiB logit memory ceiling.

### Moderate Defect 7 — Reporting Crash on Auxiliary Metadata JSONs (`src/reporting/build_all.py`)
- **Finding:** `_load_all_results` loaded every `results/*.json` blindly, which would raise `KeyError('eval_tag')` once `stylometric_clf_validation.json`, `persona_vectors_summary.json`, or `pairwise_matrix.json` exist.
- **Resolution:** Filtered strictly for dicts containing `"eval_tag"` and added a unit test in `tests/test_persona_vectors_and_reporting.py`.

### Moderate Defect 8 — Hardcoded `B2` Steering `(layer=20, alpha=1.5)` Instead of Validation Sweep (`src/pipeline.py`)
- **Finding:** `cmd_eval_steering` defaulted to `(20, 1.5)` rather than executing the preregistered validation grid search over hybrid layers and alphas.
- **Resolution:** Implemented empirical `val_prompts.jsonl` grid search across hybrid layers `[12, 16, 20, 24, 28]` x `alpha_sweep` with repetition-degeneracy filtering, persisting `results/b2_steering_sweep.json`.

### Moderate Defect 9 — Missing Pairwise Backfill, Head-to-Head `M1_oct` vs `M2_opcd`, `A7`/`G1` CLI Hooks, and `enable_thinking` Consistency (`src/pipeline.py`, `src/eval/robustness.py`, `src/training/oct.py`)
- **Finding:** Because `M1_oct` and `M2_opcd` evaluate before `B0`/`B1`, pairwise A/B vs `B1`/`B0` and direct `M1_oct` vs `M2_opcd` require a backfill step; `A3_oct_dpo_only` saved to `*_stage1_dpo/final_adapter` rather than standard `A3_oct_dpo_only_seed42/final_adapter`; `run_multiturn_dialogues` and `run_oct_prefill_recovery` did not strip `<think>...</think>` or forward `enable_thinking`; and `eval-half-baking` / `eval-thinking-ablate` were missing from `build_parser()`.
- **Resolution:** Fixed all four items cleanly in `src/pipeline.py`, `src/eval/robustness.py`, and `src/training/oct.py`.

### Minor Defect 10 — Docstring vs. Dataset Exactness & Windowing Edge Case (`src/eval/capabilities.py`, `src/eval/stylometric_clf.py`, `src/training/callbacks.py`)
- **Finding:** `load_mmlu_eval_items` docstring referenced `mmlu-redux-2.0` while loading `cais/mmlu` (`all`, test); `slice_length_matched_windows` checked global `not windows` instead of per-text `not text_windows`; `LiveDashboardTrainerCallback` could propagate transient generation errors during training.
- **Resolution:** Aligned `capabilities.py` docstring truthfully to `cais/mmlu` (`all`, 57 subjects, `test`), fixed per-text window fallback in `stylometric_clf.py`, and guarded live dashboard probes with `try/except` logging in `callbacks.py`.

---

## 3. Verified Scientific Invariants Checklist

| Invariant | Status | Verification Evidence |
|---|---|---|
| Zero system prompt on all student/eval calls | **PASS** | `format_chat_prompt` hard `assert`; `tests/test_data_leakage.py` + `tests/test_oct_and_trl_compat.py` |
| Episode-grouped 80/10/10 MLP split (zero episode leakage) | **PASS** | `mlp_corpus.py`, `canon_retriever.py` manifest guard, `stylometric_clf.py` disjoint assert |
| Exact causal LM logit shift `[:, -R-1:-1]` | **PASS** | `tests/test_chunked_kl.py` verified against dense PyTorch `F.kl_div` to `< 1e-5` (values + grads) |
| Exact 1-offset Persona Vector layer hook | **PASS** | `tests/test_persona_vectors_and_reporting.py` verified `layers[l-1]` <-> `hidden_states[l]` |
| Cross-family judge (`google/gemma-4-E4B-it`) + non-LLM suites | **PASS** | Zero Qwen-judging-Qwen code paths; `enable_thinking=False` explicit on Gemma-4 |
| Zero trainable `visual` parameters on `Qwen3.5-4B` | **PASS** | Regex `^model\.language_model\.layers\.\d+\..*` + runtime `assert not visual_trainable` |
| Single-command zero-hand-typed-number reporting | **PASS** | `src/reporting/build_all.py` reads strictly `results/*.json` |
| Unit test suite | **PASS** | `21/21` tests passing (`uv run pytest tests/ -v`) |
