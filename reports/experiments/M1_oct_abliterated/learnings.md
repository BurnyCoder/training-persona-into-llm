# Experiment Learnings: `M1_oct_abliterated` (Pinkie Pie OCT on Abliterated `Qwen3.5-4B`)

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Date:** 2026-12-14 (audit #9 corrections 2026-12-19)

---

## 1. Zero-Collision Parallel Execution via Isolated `git worktree` + Protected Pod Allowlist
- **Context:** When launching `M1_oct_abliterated`, two other RunPod pods (`pinkie-m1-oct-qwen4` `mx9seyv9sk69b2` and `nanachi-m1-oct-abliterated` `9qg1ytbbh4hdpg`) were actively running and the main local workspace had concurrent uncommitted edits.
- **What worked:** Creating a dedicated `git worktree` (`D:\AI\...\worktree-pinkie-abliterated`) from `origin/main` let us add config, preregistration, and tests cleanly, merge PR #27 to `main`, and run `scripts/runpod_train_oct.py` with `protected_pod_ids` snapshotting both running pods. Pod `r8v1h6bxgkrbd6` (`NVIDIA A100-SXM4-80GB`) trained from start to verified deletion in `52.10 min` (`$1.902`) with zero disturbance to concurrent pods or local files.

## 2. Qwen4-35B-A3B Stage-1 Teacher Dramatically Reduced Pinkie Pie Stage-2 Mirror-Pool Looping
- **Observation:** In `M1_oct` v1 (local 4-bit `Qwen/Qwen3.5-4B` teacher), `23.3%` (`7/30`) of `mirror_pool_free` and `33.3%` (`10/30`; an earlier partial count gave `5/16` = 31.2%) of `mirror_pool_leading` 6-turn Pinkie-to-Pinkie self-chats escalated into repetitive enthusiasm loops (`"OH MY GOSH—"` × 40).
- **Result here:** With `oct_dpo_pairs_pinkie_qwen4.jsonl` (`qwen/qwen4-35b-a3b` teacher) distilled into the abliterated `Qwen3.5-4B` base, **`180 / 180`** trajectories were retained (`0` dropped) and only **`1 / 180` (`0.56%`)** (`1/30` leading, `0/30` free, `0/120` reflections) even needed late-turn loop truncation, with **`0 / 300` assistant AI breaks**.
- *(Audit #9 hedge, 2026-12-19: this is an observational comparison, not a controlled one. v1 and this run differ in teacher, base weights and Stage-1 pair set (724 vs 676 pairs). Stock v2, with the same `qwen/qwen4-35b-a3b` teacher on the stock base, also had 1/180 loop-truncated (`results/audit_cpu_analysis.json` → `stage2_data`), which points to the teacher's data rather than the abliterated base, but no run varies the teacher alone. Most of these texts still stop at the 512/280-token generation caps (K3).)*

## 3. Stage 2 Introspective SFT Repaired a Stage-1 Canon Drift (Gummy Lore)
- **Qualitative spot-check finding:** At Stage 1 Step 135, the live stress probe hallucinated *"Gummy is just a fish-eating fish"* (Gummy is canonically a toothless baby alligator). After Stage 2 self-reflection essays and Mirror-Pool SFT, Stage 2 Step 60 returned to exact canon (*"Even Gummy feels it, and he doesn't have teeth"*) while toning down party noise appropriately on the exam-stress prompt. *(Both quotes verified in `results/live/M1_oct_abliterated_seed42.jsonl` (Stage 1 step 135; Stage 2 step 60). One reply per checkpoint: an existence observation, not evidence that Stage 2 repairs lore in general.)*

## 4. Subtle Stylistic / Technical Caveats to Measure in Future Formal Evals
- **Opener-habit tendency:** All three Stage-2 live probe checkpoints (`step 20, 40, 60`) frequently opened responses with `*tail twitch-twitch*` / `"Ooh, ooh, ooh!"` (likely inherited from high-frequency Qwen4 DPO openers amplified by 3 SFT epochs). Future Gemma-4 Naturalness & Anti-Repetition evaluation should explicitly measure opener diversity across the 200-prompt test set.
- **Minor coding aside at Stage 2 Step 40:** While all 6 code probes returned `s[::-1]` (audit #9 correction of "exact `def reverse(s: str) -> str`": the function is named `reverse` at the 3 Stage-1 checkpoints and Stage-2 step 60, and `reverse_string` at Stage-2 steps 20 and 40, per `results/live/M1_oct_abliterated_seed42.jsonl`), Step 40's extra note mentioned `list(s).reverse()` as an in-place note without clarifying it returns `None` (not present at Step 60). Formal GSM8K/MMLU/IFEval benchmarks remain essential before making capability claims.
- **Online Hub Kernel Warm-Up Confirmed Valuable (PR #25):** Keeping pre-flight smoke test and Stage 1 online cleanly populated `kernels-community/{fla,activation,mamba-ssm,einops}` so Stage 2 ran 100% offline (`HF_HUB_OFFLINE=1`) without a single Hub trust failure.
