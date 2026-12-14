# Experiment Learnings: `M1_oct_nanachi_abliterated` (Seed 42)

**Date:** 2026-12-14  
**Run ID:** `M1_oct_nanachi_abliterated` (seed `42`)

---

## 1. Literature & Hugging Face Forensics Beat Download-Count Heuristics
- **What we checked:** Before choosing a base model, we audited `113` Hugging Face repos for actual `.safetensors` files, `config.json` keys, tokenizer `eos_token` / `enable_thinking=False` behavior, and independent `lm-evaluation-harness` + HarmBench + KL divergence benchmarks ([Abliterlitics](https://huggingface.co/DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark)).
- **Traps avoided:**
  1. The most downloaded `Qwen3.5-4B` uncensored repo (`HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive`, 397K DLs) ships **GGUF only** (0 safetensors); its exact BF16 safetensors conversion lives at `DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark`.
  2. The most downloaded safetensors repo (`huihui-ai/Huihui-Qwen3.5-4B-abliterated`, 18.5K DLs) suffers catastrophic **`KL = 3.6506`** and **−5.90 pp MMLU / −5.46 pp GSM8K / −7.17 pp ARC-C** damage on the 4B hybrid architecture.
  3. The #2 UGI-ranked Heretic variant (`MuXodious/Qwen3.5-4B-SOMPOA-heresy-v2-MTP`) ships **`eos_token = '<|endoftext|>'`** instead of ChatML **`'<|im_end|>'`**, which would silently corrupt TRL's `chosen + tokenizer.eos_token` stop-token training!
- **Takeaway:** Always verify (a) safetensors presence, (b) independent KL & capability retention, and (c) exact `tokenizer.eos_token` and chat-template rendering on CPU before spending any GPU time.

## 2. Three Engineering Bugs Caught & Fixed Before/During Cloud Execution
1. **Multi-Base Adapter Mismatch in Local Chat UI (`src/dashboard/chat_engine.py`, PR #24):**
   - `PinkieChatEngine.chat()` previously hardcoded `exp_cfg["defaults"]["student_model_id"]` (`Qwen/Qwen3.5-4B`) for every discovered LoRA adapter. Loading an abliterated adapter onto stock `Qwen/Qwen3.5-4B` weights would silently evaluate the wrong base model!
   - **Fix:** `discover_chat_models()` now reads `adapter_config.json["base_model_name_or_path"]` for every adapter, labels abliterated models `[Nanachi • Abliterated]`, and keys `_loaded_key` by `(option.key, base_model_id)`.
2. **Bash Nested Double-Quote Bug & Hardcoded Base Download in `scripts/runpod_train_oct.py` (PR #24):**
   - `render_remote_train_script()` originally hardcoded `snapshot_download('Qwen/Qwen3.5-4B')`, and our first inline `python -c "...json.dumps(...)..."` draft created nested double quotes caught during dry-run script inspection + `bash -n`.
   - **Fix:** Switched to `export RUNPOD_MODEL_ID=...` + quoted `<<'PYEOF'` heredocs (passing `bash -n`) and added a pre-flight GPU loader & zero-system-prompt smoke test.
3. **Offline Mode vs. First-Time `transformers` Hub Kernel Downloads (PR #25):**
   - **Failure:** First RunPod attempt (`d0tsiyx06vtkcs`, ~10.9 min, `~$0.49`) failed during the pre-flight smoke test with `ValueError: Version 3 of 'kernels-community/fla' is not available in the local cache and Hugging Face Hub is in offline mode` because `HF_HUB_OFFLINE=1` was set before `transformers` had downloaded its Hub kernels (`kernels-community/fla`, `activation`, `mamba-ssm`, `einops`). Our `try / finally` safeguard immediately deleted the pod (`Remaining active pods: []`).
   - **Fix:** Run the pre-flight smoke test (eval mode) and Stage 1 (train mode) **online** so all Hub kernels cache cleanly into `/workspace/hf_home`, then run Stage 2 with `HF_HUB_OFFLINE=1`. Second run (`9qg1ytbbh4hdpg`) passed 100% end-to-end on the first try!

## 3. RTX PRO 6000 Blackwell (`$2.69/hr`) Outperformed H100 SXM (`$4.39/hr`) by `~7.2×` Cost-Efficiency
- On `M1_oct_nanachi` (H100 SXM, `$4.39/hr`), Stage 1 took `18.0 min` and Stage 2 took `51.28 min` (`~71 min` compute, `~$7.40` total), heavily throttled during autoregressive DeltaNet decoding by a slow H100 host vCPU.
- On `M1_oct_nanachi_abliterated` (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, 96 GB, `$2.69/hr`), Stage 1 took **`10.04 min`** (`1.8×` faster) and Stage 2 (180 trajectories + 69 SFT steps) took only **`7.75 min`** (**`6.6×` faster!**), completing the entire end-to-end RunPod lifecycle in **`23.01 min` for `$1.032`**!
- **Takeaway:** For 4B hybrid DeltaNet QLoRA training + batched generation, RunPod's `NVIDIA RTX PRO 6000 Blackwell Server Edition` (with faster host CPU dispatch + native Blackwell `sm_120` Tensor Cores) is dramatically faster AND 39% cheaper per hour than H100 SXM.

## 4. Scientific Observations (Preliminary — Formal Evals Postponed)
- **Near-Identical OCT Optimization Dynamics on Abliterated Weights:** Starting from `HauhauCS` abliterated weights (`KL = 0.0217` from base) produced nearly identical Stage-1 (`train_loss = 0.8776` vs. `0.8806`) and Stage-2 (`train_loss = 1.2583` vs. `1.2476`) convergence curves, `180/180` loop-free introspection trajectories (`0` AI breaks, `0%` tic-spam), and `0/18` live probe AI breaks.
- **Slightly Lower Spontaneous Tic Frequency vs. Stock Nanachi (Exploratory Observation):** Across the `180` Stage-2 introspection trajectories, the abliterated Stage-1 model used Nanachi's `"Nnaa..."`/`"Naaa..."` tic slightly less often than stock `M1_oct_nanachi` (`64.2% / 58.9% / 70.0%` vs. `66.7% / 77.8% / 80.0%` across reflections / free / leading) while still maintaining strong wry medic/delver voice and `0%` spam. Whether this translates into better or worse held-out voice authenticity and adversarial robustness awaits the postponed formal Gemma-4 evaluations.
