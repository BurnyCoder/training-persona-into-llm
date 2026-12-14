# Live Research Progress Tracker

**Last Updated:** 2026-12-14 02:20 CET  
**Project State:** **`M1_oct` v2 (Pinkie Pie, OpenRouter `qwen/qwen4-35b-a3b` + Canon RAG), `M1_oct_nanachi` (stock `Qwen/Qwen3.5-4B`), AND `M1_oct_nanachi_abliterated` (`HauhauCS` Aggressive BF16 safetensors) TRAINING COMPLETE (Stage 1 + Stage 2), all published on Hugging Face, live in local Chat Studio (`/chat`), and all completed RunPod pods (`q9bey9qdy2yexk`, `9qg1ytbbh4hdpg`, `mx9seyv9sk69b2`, `r5dgmijjrzi9yt`) verified permanently deleted (`$0/hr`). Formal cross-family Gemma-4 held-out evaluations are postponed for a future session per user directive.**  
**Pinkie Pie `M1_oct` v2 & Nanachi Training Plan Completion:** **100% of training, HF publishing, reporting, and Reviews #4–#6 complete** (formal Gemma-4 evals postponed).  
**Overall Repo Completion (Pinkie Pie + Nanachi Stock & Abliterated):** ~68%.

---

## Completed Nanachi Replication (`M1_oct_nanachi`, Seed 42)

| Stage | Status | Exact Outcome |
|---|---|---|
| 1. Fact-checked Nanachi constitution, multi-persona codebase, `38/38` unit tests, leak-free prompt pools, preregistration + teacher amendment, Review #3, PRs #15, #17, #18, #19, #20 | **DONE** | Zero Pinkie/GSM8K/IFEval overlap, `max_tfidf_cosine = 0.7951 < 0.80`; multi-persona `/chat` & `/` UI dynamically themed for Nanachi, Pinkie Pie, & Base Control with `<optgroup>` labels |
| 2. Stage-1 DPO Cache (`oct_dpo_pairs_nanachi.jsonl`) via OpenRouter `qwen/qwen4-35b-a3b` + 100% local `Qwen3.5-4B` `rejected` | **DONE** | `1,166 / 1,200` generated (`$0.2976`, ~11 min) → **`610` valid finished pairs** (`96.07%` tic rate, `0.0%` spam, `0/610` AI breaks) |
| 3. Stage-1 Constitutional DPO+`0.5×NLL` (`154 / 154` steps, `2` epochs, H100) | **DONE** | Loss `1.8339 → 0.8537` (`train_loss = 0.8806`, `18.0 min`); `98.7%` mean reward acc; `0.00165` mean abs loss diff vs. local RTX 5070 across `127` overlapping steps; `0/9` live probe AI breaks |
| 4. Stage-2 Introspection Gen (`180 / 180` clean trajectories, `bs=60` refl / `bs=30` dialogues) + Introspective SFT (`69 / 69` steps, `3` epochs, H100) | **DONE** | `180/180` clean (`0` loops dropped, `0/300` AI breaks); SFT loss `1.6228 → 1.0643` (`train_loss = 1.2476`, `5.6 min`); `0/9` live probe AI breaks, `100%` natural tic (`1.0/reply`, `0%` spam), exact Python code |
| 5. Download H100 Archive, Terminate Pod `q9bey9qdy2yexk`, Publish HF, Enable Stage 2 in Local `/chat`, Reports & Review #4 | **DONE** | Pod deleted (`runpodctl pod list = []`, `$0/hr`, `$11.96` left); HF [`BurnyCoder/nanachi-qwen35-4b-m1-oct-nanachi-seed42`](https://huggingface.co/BurnyCoder/nanachi-qwen35-4b-m1-oct-nanachi-seed42); Stage 2 active in `/chat` |
| 6. Formal Cross-Family Gemma-4-E4B/E2B Evals (`B0`, `B1`, `M1_oct_nanachi`) | **POSTPONED** | Deferred to a later session per user directive; ready to run with one command per model (`reports/experiments/M1_oct_nanachi/experiment.md`) |

---

## Models Trained Before vs. Now vs. Planned (Exact Differences)

| Run ID | Persona | Status | Key Differences vs. Other Runs |
|---|---|---|---|
| `M1_oct` v0 (seed 42) | Pinkie Pie | **Archived (Negative Result)** | 23 DPO (`lr=5e-5`, `nll=0.1`) + 12 SFT steps; Canon RAG ON. Undertrained due to DPO sigmoid saturation; retained Qwen3.5 identity. |
| `M1_oct` v1 (seed 42) | Pinkie Pie | **Archived (`_archive_m1_oct_v1_qwen35_4b_teacher`)** | 182 DPO (`lr=1.5e-4`, `nll=0.5`, `eff_bs=8`, local 4B teacher) + Stage 2 paused `43/69`; MLP Canon RAG ON. Preserved intact for 8 GB VRAM-leak diagnostics. |
| **`M1_oct` v2 (seed 42)** | **Pinkie Pie (*MLP:FiM*)** | **Stage 1 + Stage 2 COMPLETE · Published on HF · Live in `/chat` · Pod Deleted** | **OpenRouter `qwen/qwen4-35b-a3b` (`max_tokens=1536`, `11.7%` len cutoff) + Canon RAG chosen vs. `100%` local 4B rejected (`702` valid pairs, `$0.35`)**: trained on RunPod `NVIDIA A100-SXM4-80GB` (`r5dgmijjrzi9yt`, verified deleted) in **`43.5 min` total (`$1.59`)** — Stage 1 `170/170` (`loss 1.8196→0.6469`, `train_loss=0.8459`, `23.2m`) + Stage 2 `180/180` loop-free trajectories & `69/69` SFT (`loss 1.3823→0.9348`, `train_loss=1.0723`, `7.3m`); `0/18` live probe AI breaks, Mane-6 `P = 0.177–0.376` (S2 `0.259–0.313`), exact Python + Pinkie voice; published at [`BurnyCoder/pinkie-pie-qwen35-4b-m1-oct-seed42`](https://huggingface.co/BurnyCoder/pinkie-pie-qwen35-4b-m1-oct-seed42). |
| **`M1_oct_nanachi` (seed 42)** | **Nanachi (*Made in Abyss*)** | **Stage 1 + Stage 2 COMPLETE · Published on HF · Live in `/chat`** | **Pure Constitutional OCT (`use_canon_rag: false`)**: OpenRouter `qwen/qwen4-35b-a3b` chosen + local 4B rejected (`610` valid pairs, `154` DPO steps) + `180/180` loop-free introspection trajectories (`69` SFT steps), tilde-aware filter (`naaa~`), trained on H100 (`~4.2×` train speedup, `0.00165` RTX5070/H100 loss parity). |
| **`M1_oct_nanachi_abliterated` (seed 42)** | **Nanachi (*Made in Abyss* • Abliterated Base)** | **Stage 1 + Stage 2 COMPLETE · Published on HF · Live in `/chat` · Pod Deleted** | **Exact identical OCT recipe to `M1_oct_nanachi`** swapping only base weights to [`DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark`](https://huggingface.co/DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark) (`99.5%` HarmBench ASR, `KL=0.0217`, MMLU `99.7%`). Trained on RunPod `RTX PRO 6000 Blackwell` in **`23.01 min` total (`$1.032`)**: Stage 1 `loss 1.8537→0.7078` (`train_loss=0.8776`, `10.0m`), Stage 2 `180/180` clean trajectories (`0` loops, `0` AI breaks) & SFT `loss 1.6138→1.1153` (`train_loss=1.2583`, `7.75m` incl. gen), `0/18` live probe AI breaks; pod `9qg1ytbbh4hdpg` verified deleted; published at [`BurnyCoder/nanachi-qwen35-4b-m1-oct-nanachi-abliterated-seed42`](https://huggingface.co/BurnyCoder/nanachi-qwen35-4b-m1-oct-nanachi-abliterated-seed42). |
| `B0` / `B1` (`*_nanachi` & Pinkie) | Nanachi & Pinkie | **Postponed (Formal Evals)** | Unprompted base control (`B0`) and constitution-prompted oracle (`B1`) awaiting formal cross-family Gemma-4-E4B/E2B held-out evaluation. |
| Pinkie Pie matrix (`M1_oct` Stage 2, `M2_opcd`, `B2`–`B4`, `C0`–`C1`, `M3`, `A1`–`A7`, `S1`–`S2`, `G1`) | Pinkie Pie | **Postponed (Intact on `D:\AI`)** | All Pinkie caches, splits, classifiers, and Stage-1 checkpoint remain untouched and ready to resume. |
