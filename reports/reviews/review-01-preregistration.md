# Independent Adversarial NeurIPS Review #1 — Literature Review, Preregistration & Experimental Design

**Review Stage:** Post-Preregistration (Pre-Code, Pre-Results)  
**Date:** 2026-12-11  
**Reviewer Role:** Independent Adversarial NeurIPS Area Chair & Methodology Reviewer  
**Reviewed Artifacts:** `reports/literature-review.md`, `reports/state-of-the-art-review.md`, `reports/preregistration.md`, `reports/planned-runs.md`, `configs/experiments.yaml`, `configs/pinkie_constitution.yaml`, `README.md`

---

## Overall Verdict: **Weak Accept → Strong Accept After 5 Required Pre-Code Fixes**

The research framing, upstream codebase grounding (`microsoft/LMOps/opcd`, `maiush/OpenCharacterTraining`, `AlexanderDetkov/Prompt-Baking`, `safety-research/persona_vectors`, `Neph0s/CoSER`), anti-circularity cross-family judging (`google/gemma-4-E4B-it`), and episode-grouped canon splitting are unusually strong. However, an independent red-team audit identified **five substantive methodological or factual flaws** that must be corrected *before* writing code or running experiments.

---

## Major Methodological Vulnerabilities Found

### Issue 1 (Major — Confounder): Teacher `<think>`-Prefill Confounds `B4_offpolicy_sft_distill` vs. `M1_opcd` / `M3_prompt_baking`
- **Problem:** In `planned-runs.md`, `B4_offpolicy_sft_distill` was slated to use `<think>`-prefilled teacher completions (borrowed from OCT), whereas `M1_opcd` and `M3_prompt_baking` distill from the `enable_thinking=False` teacher logits. Comparing `M1` vs. `B4` under different teacher compute budgets would confound the distillation objective (on-policy reverse KL vs. off-policy CE) with teacher test-time reasoning!
- **Required Fix:** Standardize `B4_offpolicy_sft_distill` to use the exact same `enable_thinking=False` teacher distribution as `M1_opcd` and `M3_prompt_baking` so `M1` vs. `M3` vs. `B4` is a pure controlled objective comparison. Keep `<think>`-prefill strictly for `M2_oct` (where it is an explicit component of the published Open Character Training recipe, Maiya et al. 2025 `teacher.py#L438-465`) and explicitly log this teacher-mode distinction in all comparisons plus evaluate the `<think>`-prefill teacher as a diagnostic reference.

### Issue 2 (Major — Compute Normalization): Unmatched Trajectory / Step Budgets Across Paradigms
- **Problem:** `configs/experiments.yaml` set `M1_opcd` to 120 steps × 8 rollouts = 960 rollouts (0.8 epochs), while `B4` saw 2,400 passes (2 epochs) and `M3` saw 4,800 passes (2 rounds × 2 epochs). Without step/token parity tracking, advantages could reflect unequal optimization budgets rather than algorithm quality.
- **Required Fix:** Update `M1_opcd` (and `A1`, `A2`, `A6`) to **150 optimizer steps × 8 rollouts = 1,200 rollouts (1.0 full epoch over `train_prompts`)**, checkpointing at steps `{25, 50, 75, 100, 125, 150}`, and record exact `total_tokens_seen`, `optimizer_steps`, and `gpu_minutes` in every `results/*.json` file for compute-normalized reporting.

### Issue 3 (Major — Measurement Validity): Stylometric Classifier Length Shortcut Confounder
- **Problem:** Canonical MLP transcript utterances (`clean_dialog.csv`) average ~15–30 words, whereas LLM assistant answers average 100–250 words. A single Pinkie-vs-Assistant stylometric classifier could exploit text length or exclamation density rather than Pinkie-specific lexical/pragmatic identity.
- **Required Fix:** Train **two complementary deterministic classifiers** strictly on `train_episodes`:
  1. **`pinkie_vs_mane6` (6-class pony discriminator):** Trained purely on MLP transcripts of the Mane 6 (Pinkie Pie vs. Twilight Sparkle, Rainbow Dash, Applejack, Rarity, Fluttershy) — measures *Pinkie-specific* character identity independent of assistant length.
  2. **`pinkie_vs_assistant_windowed` (length-matched binary discriminator):** Slices neutral assistant responses into 15–40 word sentence windows matching canonical Pinkie utterance length distributions before training, neutralizing length shortcuts.

### Issue 4 (Moderate — Judge Calibration & Verbosity Bias): Gemma-4 Thinking Default & Response Length Confounding
- **Problem:** Gemma-4 chat templates support a `<|channel>thought` thinking channel; if accidentally triggered, single-token logprob extraction at the first token would read `<|channel>` instead of `"1"`/`"2"`/`"1".."5"`. Furthermore, LLM judges exhibit well-documented verbosity bias (Zheng et al. 2023).
- **Required Fix:** Explicitly enforce `enable_thinking=False` in `gemma_judge.py`, log mean digit probability mass (requiring $\ge 0.80$ in calibration sanity checks, invalidating $< 0.25$ per `persona_vectors/judge.py`), cap inference generation uniformly at `max_new_tokens=384` across all runs, and compute length-controlled partial correlation / regression checks in `src/eval/stats.py`.

### Issue 5 (Minor — Fact-Check): Canonical GitHub Repository URL
- **Problem:** `README.md` and `reports/preregistration.md` referenced `https://github.com/BurnyCoder/training-pinkie-pie-persona-into-llm`, whereas GitHub canonically resolves this repository to `https://github.com/BurnyCoder/training-persona-into-llm`.
- **Required Fix:** Update all canonical repository URLs across `README.md`, `reports/preregistration.md`, and `reports/progress.md` to `https://github.com/BurnyCoder/training-persona-into-llm`.

---

## Citation & Definition Verification Checklist
- [x] All 19 primary arXiv citations independently verified against `https://export.arxiv.org/api/query` XML (authors, titles, dates).
- [x] Upstream algorithm definitions checked directly against official source lines (`microsoft/LMOps/opcd`, `maiush/OpenCharacterTraining`, `AlexanderDetkov/Prompt-Baking`, `safety-research/persona_vectors`, `Neph0s/CoSER`).
- [x] No results fabricated; zero hand-typed evaluation numbers; pre/post-hoc boundary explicitly declared in `reports/preregistration.md`.
- [x] All 5 issues above resolved in pre-code amendment commit before Phase 2 implementation begins.
