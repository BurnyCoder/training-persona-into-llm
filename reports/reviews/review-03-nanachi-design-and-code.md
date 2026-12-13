# Independent Adversarial Review #3 — Pre-Training Nanachi Design, Canon, & Multi-Persona Code Audit

- **Date:** 2026-12-13
- **Scope:** Independent pre-training audit of `configs/nanachi_constitution.yaml`, `configs/experiments.yaml` (`M1_oct_nanachi`, `B1_base_system_prompt_nanachi`, `B0_base_unprompted_nanachi`), `reports/preregistration-nanachi.md`, multi-persona changes across `src/`, `tests/test_nanachi_multi_persona.py`, and generated prompt pools on `D:\AI\training-pinkie-pie-persona-into-llm\data`.
- **Auditor Posture:** Independent skeptical NeurIPS / ICLR reviewer auditing for data leakage, selection/resampling bias, upstream OCT fidelity drift, cross-persona contamination, judge circularity, canon hallucinations, and GPU/VRAM failure modes prior to launching GPU training.

---

## 1. Executive Verdict

**Pre-Fix Verdict:** Major Revisions Needed (8 concrete pre-execution defects/risks identified across canon accuracy, Unicode completion filtering, cross-persona path isolation, conditional resampling bias, and VRAM lifecycle).  
**Post-Fix Verdict:** **Approved for Phase 3.1-nanachi (`M1_oct_nanachi`) Training & Evaluation** (`35/35` unit tests passing; `0` exact overlaps, `max_tfidf_cosine = 0.7951 < 0.80`, `0` cross-persona contaminations, `0` GSM8K/IFEval overlaps).

---

## 2. Detailed Findings & Resolutions

### Critical Defect 1 — Conditional Resampling Bias in Reused Unprompted `B0` Completions (`src/data/teacher_cache.py`)
- **Finding:** The initial implementation of `_load_reusable_rejected_map()` filtered cached `oct_dpo_pairs.jsonl` entries by `ends_with_punctuation(rej_txt)`, matching only `723/1,165` shared Dolly prompts. Re-generating the remaining `442` previously-truncated prompts at `T=0.7` would give Nanachi a conditional second draw on failed prompts—introducing a subtle selection bias and inflating valid pair yield relative to single-draw `M1_oct`.
- **Resolution:** Removed `ends_with_punctuation` gating from `_load_reusable_rejected_map()`. All `1,176/1,200` verbatim-matching prompts now reuse the exact same single-draw unprompted `Qwen/Qwen3.5-4B` completion unconditionally; `valid` filtering still applies identically to every `(chosen_clean, rejected_clean)` pair afterwards.

### Critical Defect 2 — Unicode Category Bug on Nanachi's Trailing Tilde (`src/data/teacher_cache.py`)
- **Finding:** Nanachi's iconic `"naaa~"` / `"nnaa～"` verbal tic ends in `~` (U+007E, Unicode category `Sm` — Math Symbol) rather than category `P` (Punctuation). The original `ends_with_punctuation()` check would have silently discarded valid Nanachi DPO completions ending in `~`.
- **Resolution:** Extended `ends_with_punctuation()` with `_EXPRESSIVE_TERMINAL_CHARS = frozenset({"~", "～", "〜"})` and added regression tests in `tests/test_nanachi_multi_persona.py`.

### Critical Defect 3 — Cross-Persona Path, Prompt, Judge, & HF Slug Hardcoding (`src/training/oct.py`, `src/eval/gemma_judge.py`, `src/eval/harness.py`, `src/reporting/hf_publish.py`)
- **Finding:** Running a second persona without isolation would have (a) overwritten or reused Pinkie Pie's `oct_dpo_pairs.jsonl` and `train_prompts.jsonl` (contaminating Nanachi with 35 Ponyville prompts), (b) evaluated Nanachi against Pinkie's `test_adversarial_prompts.jsonl`, Mane-6 MLP stylometric classifier, and MLP `canonical_pinkie_nll`, (c) prompted `google/gemma-4-E4B-it` to grade Nanachi on Pinkie Pie's rubric, and (d) overwritten Pinkie Pie's HF model repo slug.
- **Resolution:** Scoped train/adversarial pools, DPO caches, Stage-2 trait-free `i_system`, Gemma-4 judge templates (`build_judge_templates`), pairwise oracle/control tags, non-LLM telemetry (`analyze_lexical_markers`), and HF slugs (`build_hf_repo_id`) cleanly by `persona`, preserving 100% backward compatibility for all `27` existing Pinkie Pie tests.

### Critical Defect 4 — Canonical Lore Hallucinations Caught Pre-Training (`configs/nanachi_constitution.yaml`)
- **Finding:** Initial draft notes conflated Faputa's canonical scent (*"the sun and sweet potatoes"*) with Nanachi's sweet fragrance (Vol. 5 *Nanachi Smell Chart* / Kadokawa release), misstated fur color (`white/cream` vs. cream/tan light beige body fur + messy white hair + yellow-green horizontal-pupil eyes), omitted Nanachi's reluctant Ido Front surgical assistantship and terminally injured delver poison experiments, and mischaracterized Mitty's handmade bird doll.
- **Resolution:** Independently verified every lore detail against *Made in Abyss* primary wiki pages and manga extras, corrected `configs/nanachi_constitution.yaml`, and added unit assertions verifying zero `"sunshine"` / `"Pinkie"` / `"Ponyville"` leakage.

### Moderate Defect 5 — Same-Process Stage 1 → Stage 2 VRAM Fragmentation & Stage-2 Checkpoint Cadence (`src/training/oct.py`, `configs/experiments.yaml`)
- **Finding:** `M1_oct` Learning #4 documented a `~2.4 GiB` CUDA allocator leak when transitioning Stage 1 → Stage 2 in one Python process (`280s/step` WDDM paging vs. `14s/step` in a fresh process), and `save_steps=45` lost 43/69 Stage-2 steps during an OS reboot.
- **Resolution:** Added `--stage {all,stage1,stage2}` to `src/pipeline.py train` so Stage 1 and Stage 2 execute in separate fresh processes with `HF_HUB_OFFLINE=1`, and set `checkpoint_every_steps_sft: 20` on `M1_oct_nanachi`.

### Moderate Defect 6 — Anti-Caricature Guardrail for Pure Constitutional OCT (`src/eval/robustness.py`, `configs/nanachi_constitution.yaml`)
- **Finding:** Without a speaker-labeled *Made in Abyss* episode transcript CSV, training a stylometric classifier on Nanachi's own teacher outputs would create teacher-evaluator circularity; conversely, tracking only `"nnaa"` tic presence could reward cartoonish `"nnaa"` spam.
- **Resolution:** Kept non-LLM lexical telemetry strictly non-circular (`analyze_lexical_markers`), reporting BOTH natural tic presence rate AND anti-caricature spam rate (`> 3` occurrences/reply), explicitly gated in `reports/preregistration-nanachi.md` (`spam_rate < 10%`), alongside independent cross-family `google/gemma-4-E4B-it` + `E2B-it` calibration judging.

---

## 3. Verified Pre-Training Checks
- **Unit Test Suite:** `uv run pytest tests/ -v` → **`35 / 35` passed** (`27` legacy Pinkie Pie + `8` new Nanachi multi-persona tests).
- **Prompt Pool Leakage Audit (`train_prompts_nanachi.jsonl` vs. `600` held-out prompts + GSM8K/IFEval):**
  - Exact overlap: **`0`**
  - Max TF-IDF 1–2-gram cosine similarity: **`0.7951`** (`"What is the capital of Alabama?"` vs. `"What is the capital of Germany?"` — strictly `< 0.80`)
  - Pinkie Pie / Ponyville contamination: **`0`** in train, **`0`** in adversarial test
  - GSM8K / IFEval exact overlap: **`0`**
  - Unconditional single-draw `B0` rejected reuse hits: **`1,176 / 1,200`**
