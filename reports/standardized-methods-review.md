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
| Saturation monitoring | The DPO gradient weight is $\sigma(-\beta\Delta)$ (Rafailov et al., §4); IPO was proposed partly because DPO can drive the margin to extremes on deterministic preferences ([Azar et al., 2023](https://arxiv.org/abs/2310.12036)) | Margins were logged but not acted on; the TRL-logged batch-mean margin exceeds 10 within about 10 steps (K2). Per-pair margins are not logged, so this is consistent with, but does not show, a saturated DPO term (preregistration §8 item 7) | DPO and NLL terms now logged separately; K2 discriminator run on the to-do list |
| Length bias | DPO exploits length differences between chosen and rejected ([Park et al., 2024](https://arxiv.org/abs/2403.19159)) | Chosen longer than rejected in most Pinkie v2 pairs (M2) | Disclosed; length-controlled variant not run |
| Constitution-driven data | Constitutional AI: model-written responses guided by written principles ([Bai et al., 2022](https://arxiv.org/abs/2212.08073)); OCT applies this to character ([Maiya et al., 2025](https://arxiv.org/abs/2511.01689)) | Persona constitutions + system-prompted teacher | Matches. Upstream OCT also uses a larger, different teacher, GLM 4.5 Air ("We use GLM 4.5 Air … as a teacher", Maiya et al. §2.3; [GLM-4.5 Team / Zeng et al., 2025](https://arxiv.org/abs/2508.06471); default of [`teacher.py#L192`](https://github.com/maiush/OpenCharacterTraining/blob/main/character/distillation/teacher.py#L192)); our 35B-A3B teacher deviates only from our own preregistration, which planned the prompted 4B base (deviation D9) |

## 2. Context Distillation (OPCD, Prompt Baking; planned)

| Topic | Standard method (source) | This repo | Gap / action |
|---|---|---|---|
| Context distillation | Train the unprompted model to match the prompted one ([Askell et al., 2021](https://arxiv.org/abs/2112.00861); [Snell et al., 2022](https://arxiv.org/abs/2209.15189)) | `B4` (off-policy SFT), `M3` (forward KL), `M2` (on-policy reverse KL) | Matches |
| On-policy distillation | Student-sampled sequences, teacher token-level scores ([Agarwal et al., 2024](https://arxiv.org/abs/2306.13649); [Ye et al., 2026](https://arxiv.org/abs/2602.12275)) | Pure ancestral sampling (`top_k=0`, `top_p=1`) after the audit fix | Fixed before any run (it previously inherited `top_k=50`) |
| KL estimator | Full-vocabulary KL ([Prompt Baking `train_loop.py#L232-L237`](https://github.com/AlexanderDetkov/Prompt-Baking/blob/main/train_loop.py#L232-L237)); OPCD restricts the sum to the student's top-$k$ by default ([Ye et al., 2026](https://arxiv.org/abs/2602.12275), §3); merging with the teacher's top-$k$ and renormalizing are upstream non-default options (`kl_merge_indice`, `kl_renorm_topk` = `False` in [`ppo_trainer.yaml#L232-L234`](https://github.com/microsoft/LMOps/blob/main/opcd/verl/verl/trainer/config/ppo_trainer.yaml#L232-L234)) | Merged top-256, renormalized; covered mass logged | Disclosed as a biased approximation |
| Prompt Baking | Forward KL on teacher samples; half-baking = early stopping (§3.1); Pursuit = iterate with the previous baked model as teacher (§4, Eq. 4) ([Bhargava et al., 2024](https://arxiv.org/abs/2409.13697)); upstream sampling temperature defaults to 2.0 ([`generate_data.py#L23`](https://github.com/AlexanderDetkov/Prompt-Baking/blob/main/generate_data.py#L23)) | Pursuit teacher = previous round's adapter (fixed); `A7` LoRA-scale sweep relabelled; `A7b` = true half-baking; sampling $T = 1.5$ | Fixed before any run; $T = 1.5$ is our choice (upstream scripts use 1–20) |

## 3. Activation Steering & Persona Vectors (planned)

| Topic | Standard method (source) | This repo | Gap / action |
|---|---|---|---|
| Vector extraction | ActAdd takes the activation difference of a *single* contrast pair of prompts, e.g. "Love" − "Hate" ([Turner et al., 2023](https://arxiv.org/abs/2308.10248); abstract: it "works with a single pair of data points"; example in §1); the difference of *mean* activations over many positive/negative pairs is Contrastive Activation Addition (CAA; [Rimsky et al., 2024](https://arxiv.org/abs/2312.06681), ACL 2024; the arXiv record now lists the first author as Nina Panickssery); persona vectors take the mean difference between responses to trait-eliciting vs. trait-suppressing system prompts, keeping only pairs that pass trait and coherence filters ([Chen et al., 2025](https://arxiv.org/abs/2507.21509); [`generate_vec.py#L40-L43`](https://github.com/safety-research/persona_vectors/blob/main/generate_vec.py#L40-L43)) | Persona system prompt vs. a neutral-assistant system prompt (negatives previously had none) | Fixed before any run |
| Controls | Random directions of matched norm (ActAdd injects random vectors scaled to the steering vector's per-position norm, [Turner et al., 2023](https://arxiv.org/abs/2308.10248), App. G, Fig. 10); layer sweeps (Turner et al., 2023, Fig. 3; [Rimsky et al., 2024](https://arxiv.org/abs/2312.06681), "we sweep over all layers"; Chen et al., 2025, §2 and App. B.4) | `C0` norm-matched random vectors, 3 seeds (previously 1); `B2` sweep now includes DeltaNet layers | Fixed before any run |
| Directional ablation | Project out the direction at every layer ([Arditi et al., 2024](https://arxiv.org/abs/2406.11717)) | `G1` ablates one layer | Disclosed; all-layer ablation is a to-do |

## 4. Persona / Role-Play Evaluation

| Topic | Standard method (source) | This repo | Gap / action |
|---|---|---|---|
| Benchmarks | Role-play benchmarks with LLM judges and character-specific rubrics: RoleLLM ([Wang, Z. M. et al., 2023](https://arxiv.org/abs/2310.00746)), CharacterEval ([Tu et al., 2024](https://arxiv.org/abs/2401.01275)), InCharacter (psychological interviews; [Wang, X. et al., 2023](https://arxiv.org/abs/2310.17976)), PersonaGym ([Samuel et al., 2024](https://arxiv.org/abs/2407.18416)), CoSER ([Wang et al., 2025](https://arxiv.org/abs/2502.09082)) | 5-dimension rubric adapted from CoSER/PersonaGym; custom prompt pools | No established benchmark covers these two characters; a held-out identity probe set is added (to-do: run it) |
| "Breaking character" | CoSER penalizes "helpful AI assistant" behaviour as a flaw ([`gca_evaluation/prompts.py#L75`](https://github.com/Neph0s/CoSER/blob/main/gca_evaluation/prompts.py#L75)) | Regex AI-break detector + judge rubric | The regex is a lower bound; identity must be probed directly (K1) |
| Non-LLM style metrics | Authorship classifiers must separate style from content: evaluate with topic held out or swapped between train and test ([Altakrori et al., 2021](https://arxiv.org/abs/2104.08530), Findings of EMNLP), and use content-controlled negatives, i.e. texts from the same conversation or domain by other authors ([Wegmann et al., 2022](https://arxiv.org/abs/2204.04907)). Applied here, that means close negatives (other characters of the same work) and splits by source (episode). The two papers support the principle; this specific protocol is ours | 6-class head (exploratory, fails its gate); windowed head not persona-specific (K6) | Relabelled; not used as fidelity evidence |

## 5. LLM-as-a-Judge

| Topic | Standard method (source) | This repo | Gap / action |
|---|---|---|---|
| Scoring | Probability-weighted score over score tokens ([Liu et al., 2023](https://arxiv.org/abs/2303.16634), G-Eval) | Same; items with too little score-token mass are now excluded and counted rather than imputed | Fixed before any run |
| Position bias | Evaluate both orders; the conservative rule declares a win only if an answer is preferred in both orders and a tie otherwise ([Zheng et al., 2023](https://arxiv.org/abs/2306.05685), §3.4; randomized positions are the alternative given there) | A/B swap; reports both the order-averaged win probability and the consistent win / loss / tie-or-inconsistent rates (`src/eval/gemma_judge.py::summarize_pairwise`) | Matches |
| Self-preference | Avoid judging a model with itself: LLM evaluators recognize and favor their own generations ([Panickssery et al., 2024](https://arxiv.org/abs/2404.13076)); excluding the whole model family is a conservative extension of that finding | Gemma-4 judges Qwen outputs | Matches |
| Reliability | Validate the LLM judge against human judgments before use ([Bavaresco et al., 2025](https://arxiv.org/abs/2406.18403), ACL 2025) and report chance-corrected agreement, not only percent agreement ([Thakur et al., 2025](https://arxiv.org/abs/2406.12624), GEM workshop); MT-Bench reports judge–human agreement ([Zheng et al., 2023](https://arxiv.org/abs/2306.05685)) | `gemma-4-E2B-it` calibration (Cohen's κ, Spearman ρ) on 50 prompts; no human ratings | Human spot-ratings are a to-do |

## 6. Capability Guardrails

| Topic | Standard method (source) | This repo | Gap / action |
|---|---|---|---|
| Harness | [EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) task definitions (GSM8K `strict-match` / `flexible-extract` filters in [`gsm8k.yaml`](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/gsm8k/gsm8k.yaml); log-likelihood MMLU, `output_type: multiple_choice` in [`_default_template_yaml`](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/mmlu/default/_default_template_yaml)) | Own generation-based graders; GSM8K extraction aligned with lm-eval; MMLU last-marker extraction (case-sensitive) after the audit fix | Subset sizes (n = 150/200/100) give wide CIs; the full official sets are a to-do |
| MMLU variant | MMLU ([Hendrycks et al., 2021](https://arxiv.org/abs/2009.03300)); MMLU-Redux fixes erroneous items ([Gema et al., 2024](https://arxiv.org/abs/2406.04127)) | `cais/mmlu` (preregistered: MMLU-Redux) | Deviation D1 |
| Instruction following | IFEval: 25 verifiable instruction types, "around 500 prompts" ([Zhou et al., 2023](https://arxiv.org/abs/2311.07911), abstract); 541 in the released [`google/IFEval`](https://huggingface.co/datasets/google/IFEval) split | Custom 8-family IFEval-style set | Deviation D2; labelled "IFEval-style" |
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
| Power | Many NLP comparisons are underpowered; estimate power before running ([Card et al., 2020](https://arxiv.org/abs/2010.06595)) | Δcap CI half-width (±4–6 pp) is close to the 5 pp margin | Both verdicts will be reported: the preregistered point-estimate rule and a lower-CI-bound rule added before evaluation (preregistration §7 item 1); larger sets are a to-do |
| Scholarship | Separate explanation from speculation, and avoid overclaiming ([Lipton & Steinhardt, 2018](https://arxiv.org/abs/1807.03341)) | Evidence type stated per claim; unverifiable claims withdrawn | Ongoing |

## 9. Parameter-Efficient Training

| Topic | Standard method (source) | This repo | Gap / action |
|---|---|---|---|
| LoRA / QLoRA | Low-rank adapters on a 4-bit NF4 frozen base ([Hu et al., 2021](https://arxiv.org/abs/2106.09685); [Dettmers et al., 2023](https://arxiv.org/abs/2305.14314)) | r = 16, α = 32, all text decoder blocks | Upstream OCT uses r = 64; deviation listed |
| Publishing adapters | Load the adapter into the same model class and module tree it was trained on ([PEFT docs](https://huggingface.co/docs/peft/index)) | The HF cards used the multimodal class (0/496 tensors loaded); fixed to `AutoModelForCausalLM` | Fixed in audit #8 |
