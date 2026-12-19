# Standardized Methods Review

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Date:** 2026-12-19 (written during independent audit #8; complements [literature-review.md](literature-review.md) and [state-of-the-art-review.md](state-of-the-art-review.md))

This review asks one question per component: *what is the standard way to do this in the field, and does this repo do it that way?* Each row gives the standard method with its source, what the repo does, and any gap. "Gap" items are either fixed before evaluation (preregistration amendment §7) or listed in the README to-do. Every arXiv ID below was checked against the arXiv API on 2026-12-19.

---

## 1. Preference Optimization (OCT Stage 1)

| Topic | Standard method (source) | This repo | Gap / action |
|---|---|---|---|
| Objective | DPO: $-\log\sigma(\beta\Delta)$ on (chosen, rejected) pairs with a frozen reference ([Rafailov et al., 2023](https://arxiv.org/abs/2305.18290)) | TRL 1.20 `DPOTrainer`, `loss_type=["sigmoid","sft"]`, β = 0.1, reference = base with the adapter disabled | Matches |
| NLL on chosen | DPO + NLL, because chosen log-probabilities fall under plain DPO ([Pang et al., 2024](https://arxiv.org/abs/2404.19733)); upstream OCT uses weight 0.1 ([`maiush/OpenCharacterTraining`](https://github.com/maiush/OpenCharacterTraining)) | weight 0.5 | Deviation; listed in the README upstream-deviation table |
| Saturation monitoring | The DPO gradient weight is $\sigma(-\beta\Delta)$ (Rafailov et al., §4); IPO was proposed partly because DPO can drive the margin to extremes on deterministic preferences ([Azar et al., 2023](https://arxiv.org/abs/2310.12036)) | Margins were logged but not acted on; they exceed 10 within about 10 steps (K2) | DPO and NLL terms now logged separately; K2 discriminator run on the to-do list |
| Length bias | DPO exploits length differences between chosen and rejected ([Park et al., 2024](https://arxiv.org/abs/2403.19159)) | Chosen longer than rejected in most Pinkie v2 pairs (M2) | Disclosed; length-controlled variant not run |
| Constitution-driven data | Constitutional AI: model-written responses guided by written principles ([Bai et al., 2022](https://arxiv.org/abs/2212.08073)); OCT applies this to character ([Maiya et al., 2025](https://arxiv.org/abs/2511.01689)) | Persona constitutions + system-prompted teacher | Matches in spirit; the teacher is a larger model (deviation D9) |

## 2. Context Distillation (OPCD, Prompt Baking; planned)

| Topic | Standard method (source) | This repo | Gap / action |
|---|---|---|---|
| Context distillation | Train the unprompted model to match the prompted one ([Askell et al., 2021](https://arxiv.org/abs/2112.00861); [Snell et al., 2022](https://arxiv.org/abs/2209.15189)) | `B4` (off-policy SFT), `M3` (forward KL), `M2` (on-policy reverse KL) | Matches |
| On-policy distillation | Student-sampled sequences, teacher token-level scores ([Agarwal et al., 2024](https://arxiv.org/abs/2306.13649); [Ye et al., 2026](https://arxiv.org/abs/2602.12275)) | Pure ancestral sampling (`top_k=0`, `top_p=1`) after the audit fix | Fixed before any run (it previously inherited `top_k=50`) |
| KL estimator | Full-vocabulary KL; top-k renormalization is an upstream non-default option | Merged top-256, renormalized; covered mass logged | Disclosed as a biased approximation |
| Prompt Baking | Forward KL on teacher samples; half-baking = early stopping; Pursuit = iterate with the previous baked model as teacher ([Bhargava et al., 2024](https://arxiv.org/abs/2409.13697)) | Pursuit teacher = previous round's adapter (fixed); `A7` LoRA-scale sweep relabelled; `A7b` = true half-baking | Fixed before any run |

## 3. Activation Steering & Persona Vectors (planned)

| Topic | Standard method (source) | This repo | Gap / action |
|---|---|---|---|
| Vector extraction | Difference of mean activations between contrastive prompts ([Turner et al., 2023](https://arxiv.org/abs/2308.10248); [Rimsky et al., 2024](https://arxiv.org/abs/2312.06681)); persona vectors from trait-eliciting vs. trait-suppressing system prompts ([Chen et al., 2025](https://arxiv.org/abs/2507.21509)) | Persona system prompt vs. a neutral-assistant system prompt (negatives previously had none) | Fixed before any run |
| Controls | Random directions of matched norm; layer sweeps | `C0` norm-matched random vectors, 3 seeds (previously 1); `B2` sweep now includes DeltaNet layers | Fixed before any run |
| Directional ablation | Project out the direction at every layer ([Arditi et al., 2024](https://arxiv.org/abs/2406.11717)) | `G1` ablates one layer | Disclosed; all-layer ablation is a to-do |

## 4. Persona / Role-Play Evaluation

| Topic | Standard method (source) | This repo | Gap / action |
|---|---|---|---|
| Benchmarks | Role-play benchmarks with LLM judges and character-specific rubrics: RoleLLM ([Wang, Z. M. et al., 2023](https://arxiv.org/abs/2310.00746)), CharacterEval ([Tu et al., 2024](https://arxiv.org/abs/2401.01275)), InCharacter (psychological interviews; [Wang, X. et al., 2023](https://arxiv.org/abs/2310.17976)), PersonaGym ([Samuel et al., 2024](https://arxiv.org/abs/2407.18416)), CoSER ([Wang et al., 2025](https://arxiv.org/abs/2502.09082)) | 5-dimension rubric adapted from CoSER/PersonaGym; custom prompt pools | No established benchmark covers these two characters; a held-out identity probe set is added (to-do: run it) |
| "Breaking character" | CoSER penalizes "helpful AI assistant" behaviour as a flaw | Regex AI-break detector + judge rubric | The regex is a lower bound; identity must be probed directly (K1) |
| Non-LLM style metrics | Authorship classifiers must be validated against close negatives (other characters of the same work) and split by source | 6-class head (exploratory, fails its gate); windowed head not persona-specific (K6) | Relabelled; not used as fidelity evidence |

## 5. LLM-as-a-Judge

| Topic | Standard method (source) | This repo | Gap / action |
|---|---|---|---|
| Scoring | Probability-weighted score over score tokens ([Liu et al., 2023](https://arxiv.org/abs/2303.16634), G-Eval) | Same; items with too little score-token mass are now excluded and counted rather than imputed | Fixed before any run |
| Position bias | Evaluate both orders and average ([Zheng et al., 2023](https://arxiv.org/abs/2306.05685)) | A/B swap | Matches |
| Self-preference | Avoid judging a model with itself or its family ([Panickssery et al., 2024](https://arxiv.org/abs/2404.13076)) | Gemma-4 judges Qwen outputs | Matches |
| Reliability | Report agreement with a second judge or humans | `gemma-4-E2B-it` calibration (Cohen's κ, Spearman ρ) on 50 prompts; no human ratings | Human spot-ratings are a to-do |

## 6. Capability Guardrails

| Topic | Standard method (source) | This repo | Gap / action |
|---|---|---|---|
| Harness | [EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) task definitions (GSM8K `strict-match` / `flexible-extract`; log-likelihood MMLU) | Own generation-based graders; GSM8K extraction aligned with lm-eval; MMLU last-marker extraction (case-sensitive) after the audit fix | Subset sizes (n = 150/200/100) give wide CIs; the full official sets are a to-do |
| MMLU variant | MMLU ([Hendrycks et al., 2021](https://arxiv.org/abs/2009.03300)); MMLU-Redux fixes erroneous items ([Gema et al., 2024](https://arxiv.org/abs/2406.04127)) | `cais/mmlu` (preregistered: MMLU-Redux) | Deviation D1 |
| Instruction following | IFEval: 25 verifiable instruction types, 541 prompts ([Zhou et al., 2023](https://arxiv.org/abs/2311.07911)) | Custom 8-family IFEval-style set | Deviation D2; labelled "IFEval-style" |
| Math | GSM8K ([Cobbe et al., 2021](https://arxiv.org/abs/2110.14168)) | 150-item subset | Matches (subset) |

## 7. Data Splits & Contamination

| Topic | Standard method (source) | This repo | Gap / action |
|---|---|---|---|
| Grouped splits | Split by the unit that shares information (here: episode) to avoid leakage ([scikit-learn group cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html#group-k-fold); [Lones, 2021](https://arxiv.org/abs/2108.02497)) | Episode-grouped 80/10/10 split | Two-part episodes span splits; their partners are excluded at evaluation time |
| Benchmark contamination | n-gram overlap checks against benchmark test sets (13-gram overlap in [Brown et al., 2020](https://arxiv.org/abs/2005.14165), Appendix C) | 13-gram + exact-match test against GSM8K and the IFEval-style items | MMLU not checked (not cached locally) |
| Near-duplicate prompts | Deduplicate across splits | TF-IDF cosine < 0.80 across prompt splits | The 3 live probes are not held out (disclosed) |

## 8. Statistics & Reporting

| Topic | Standard method (source) | This repo | Gap / action |
|---|---|---|---|
| Count CIs | Exact binomial (Clopper–Pearson) intervals for small n ([Clopper & Pearson, 1934](https://doi.org/10.1093/biomet/26.4.404)) | All counts in the audit tables | Matches |
| Mean CIs & paired tests | Bootstrap ([Efron & Tibshirani, 1993](https://doi.org/10.1201/9780429246593)); paired tests on the same items, with clustered SEs for correlated items ([Miller, 2024](https://arxiv.org/abs/2411.00640)); test choice per [Dror et al., 2018](https://aclanthology.org/P18-1128/) | Paired bootstrap, paired permutation and exact McNemar tests; per-item results saved | Live-probe replies are correlated (6 checkpoints × 3 prompts); no clustered SEs yet |
| Multiple comparisons | Benjamini–Hochberg FDR per family ([Benjamini & Hochberg, 1995](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x)) | Implemented in `src/eval/analysis.py` | Fixed before any evaluation |
| Power | Many NLP comparisons are underpowered; estimate power before running ([Card et al., 2020](https://arxiv.org/abs/2010.06595)) | Δcap CI half-width (±4–6 pp) is close to the 5 pp margin | Decision moved to the lower CI bound; larger sets are a to-do |
| Scholarship | Separate explanation from speculation, and avoid overclaiming ([Lipton & Steinhardt, 2018](https://arxiv.org/abs/1807.03341)) | Evidence type stated per claim; unverifiable claims withdrawn | Ongoing |

## 9. Parameter-Efficient Training

| Topic | Standard method (source) | This repo | Gap / action |
|---|---|---|---|
| LoRA / QLoRA | Low-rank adapters on a 4-bit NF4 frozen base ([Hu et al., 2021](https://arxiv.org/abs/2106.09685); [Dettmers et al., 2023](https://arxiv.org/abs/2305.14314)) | r = 16, α = 32, all text decoder blocks | Upstream OCT uses r = 64; deviation listed |
| Publishing adapters | Load the adapter into the same model class and module tree it was trained on ([PEFT docs](https://huggingface.co/docs/peft/index)) | The HF cards used the multimodal class (0/496 tensors loaded); fixed to `AutoModelForCausalLM` | Fixed in audit #8 |
