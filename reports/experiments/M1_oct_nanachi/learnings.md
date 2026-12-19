# Experiment Learnings: `M1_oct_nanachi` (Nanachi — Pure Constitutional OCT, Seed 42)

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Date:** 2026-12-14

---

## 1. Canon Fact-Checking & Constitution Hygiene
- **Issue caught during pre-implementation review:** An initial draft constitution conflated **Faputa's** scent (*"sun and sweet potatoes"*) with **Nanachi's** scent (sweet caramel/cotton-candy), omitted Nanachi's forced reluctant surgical assistantship at Ido Front and Fourth-Layer hideout medical mastery, and blurred Fourth- vs. Sixth-Layer canon (*Iruburu* / Belaf's memories).
- **Fix & Lesson:** Cross-verified every lore point against primary *Made in Abyss* sources before locking `configs/nanachi_constitution.yaml` and added regression unit tests (`test_nanachi_constitution_schema_and_canon_guardrails` ensuring `"sunshine" not in rendered_teacher.lower()`). Never rely on fuzzy anime memory when authoring a constitutional persona.

## 2. Expressive Punctuation & Zero Conditional Resampling Bias
- **Tilde (`~`) punctuation bug:** Nanachi's signature `"naaa~"` ends with Unicode category `Sm` (`~`, `～`, `〜`) rather than `P` (punctuation), which would have silently dropped valid DPO pairs. Extending `ends_with_punctuation` in `src/data/teacher_cache.py` with `_EXPRESSIVE_TERMINAL_CHARS` and adding a dedicated unit test fixed this cleanly.
- **Unconditional `B0` rejected reuse:** Filtering reusable local `B0` `rejected_text` completions by `ends_with_punctuation` before matching would have silently re-rolled truncated `B0` draws (introducing conditional resampling selection bias!). Removing the pre-filter preserved exact single-draw `B0` rejected completions across all `1,200/1,200` prompts.

## 3. OpenRouter Cross-Size Teacher (`qwen/qwen4-35b-a3b`) — 26× Speedup & Duplicate `.env` Catch
- **Speed & quality win:** Local 4-bit `Qwen/Qwen3.5-4B` Stage-1 DPO pair generation ran at `~114s/batch` (`~4.8 h` for 1,200 prompts). Switching Stage-1 chosen generation to concurrent OpenRouter `qwen/qwen4-35b-a3b` (`12` workers, `reasoning={"effort": "low", "exclude": True}`) generated `1,166 / 1,200` pairs in **~11 minutes** for **`$0.2976`** total (`96.07%` valid tic presence, `0.0%` tic-spam, `0/610` AI breaks) while keeping `100%` exact local `Qwen/Qwen3.5-4B` `rejected_text` completions.
- **Auth debugging lesson:** Initial OpenRouter calls returned `HTTP 401 ("User not found.")` because `.env` contained two `OPENROUTER_API_KEY` lines (a stale second entry overriding the valid first entry). Removing the duplicate line immediately restored `HTTP 200`.
- **Scientific caveat recorded:** Because `qwen/qwen4-35b-a3b` is a larger MoE teacher than Pinkie Pie's `Qwen/Qwen3.5-4B` self-teacher, `M1_oct_nanachi` is explicitly documented as cross-size teacher OCT (amended in `reports/preregistration-nanachi.md` prior to training) rather than a controlled same-teacher comparison against `M1_oct`.

## 4. H100 vs. Laptop RTX 5070: Training Was `4.2×` Faster, Yet `bs=8` Generation Was `1.7×` SLOWER!
- **Discovery:** While H100 80 GB ran Stage-1 DPO QLoRA training **`~4.2×` faster** than local RTX 5070 (`4.8–5.7 s/step` vs. `22.6–23.8 s/step`), Stage-2 autoregressive `generate()` at laptop-hardcoded `batch_size=8` ran **`1.7×` SLOWER** on H100 (`238.1 s/batch` vs. `~138 s/batch` locally) at **`0%` GPU util / `6.0 GB` VRAM / `100%` of 1 CPU core**!
- **Root cause:** Autoregressive decoding of `Qwen/Qwen3.5-4B`'s 24 Gated DeltaNet layers in PyTorch is **single-core CPU-kernel-launch-bound**, and the RunPod Intel Xeon 8470 vCPU was frequency-throttled (`33%` scaling ≈ `1.25 GHz`) relative to a laptop CPU's ~5 GHz single-core boost. We also discovered `run_multiturn_dialogues` in `src/eval/robustness.py` was running sequentially at `batch_size=1` (`180` sequential calls per model).
- **Fix (`PR #18`, `9f17845`):** Added `recommend_inference_batch_size` in `src/utils/model_loader.py` (keeping `bs=8` on 8 GB GPUs while automatically scaling to `bs=60` for introspection and `bs=64` / `mt=30` for evaluation on `≥40 GB` GPUs) plus batched `run_multiturn_dialogues`.
- **Measured result:** `OCT self-reflection` jumped **`3.4×`** from `29.76 s/essay` (`bs=8`) to **`8.77 s/essay`** (`524s` per batch of `60` using only `19.6 / 80 GB` VRAM), finishing all `120` essays in `17m 28s` and all `60` 6-turn dialogues in `26m 46s`.

## 5. Exact Cross-Hardware Reproducibility & Zero Stage-2 Loop Pathology
- **Blackwell vs. Hopper numerical parity:** Running Stage 1 identically on local RTX 5070 Laptop GPU (`sm_120`, steps `1..127` before user stopped local run) and RunPod H100 (`sm_90`, `1..154`) produced **`mean_abs_loss_diff = 0.00165`** across `127` overlapping steps (`step 1: 1.8339 vs 1.8339`, `step 127: 0.7934 vs 0.7928`) — strong empirical validation of deterministic seed/data pipeline reproducibility.
- **Contrast with Pinkie Pie Mirror-Pool loops:** On hyperactive Pinkie Pie (`M1_oct`), `23.3%` (`free`) and `33.3%` (`leading`, audit #8 recount) of 6-turn self-chats spiraled into `"YES! YES! YES!..."` exclamation loops. On Nanachi's dry, grounded register, **`180 / 180` (`100%`)** of self-reflection and self-interaction trajectories passed deterministic trigram loop sanitization cleanly with `0 / 300` assistant AI breaks and `0.0%` tic-spam!

## 6. Audit Observation for Future Improvement
- **Live callback lexical telemetry gap:** During post-training audit of `results/live/M1_oct_nanachi_seed42.jsonl`, `LiveDashboardTrainerCallback` recorded `val_ai_break_rate = 0.0` and full verbatim probe replies, but did not yet populate `val_lexical_tic_rate` in the JSONL row (so live probe tic metrics had to be computed post-hoc via `analyze_lexical_markers`). Adding live `val_lexical_tic_rate` logging inside `src/training/callbacks.py` for non-Pinkie personas is a clean 10-line follow-up before future multi-persona training runs.
