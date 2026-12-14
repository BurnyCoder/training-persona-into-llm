# Technical Methodology & Design Documentation

**Project:** System-Prompt-Free Persona Internalization in `Qwen/Qwen3.5-4B` (Pinkie Pie & Nanachi)  
**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Last Updated:** 2026-12-14

---

## 1. Problem Formulation

Let $\pi_{\theta_0}(\cdot \mid c, x)$ denote the frozen pretrained instruction-tuned language model (`Qwen/Qwen3.5-4B`) conditioned on privileged persona context $c$ (either the Pinkie Pie character constitution plus top-3 retrieved canonical *My Little Pony: Friendship is Magic* utterances, or the Pure Constitutional Nanachi policy from *Made in Abyss* with `use_canon_rag: false`) and user query $x$. Our objective is to learn a lightweight low-rank parameter update $\Delta\theta$ (QLoRA adapters strictly within the 32-layer language backbone, freezing the vision encoder) such that the **context-free** student policy $\pi_{\theta_0 + \Delta\theta}(\cdot \mid x)$ matches or surpasses $\pi_{\theta_0}(\cdot \mid c, x)$ across arbitrary user prompts—including technical/mathematical/coding queries, emotional support, multi-turn dialogues, and adversarial persona-override attempts—while keeping general capability degradation bounded ($\Delta_{\text{cap}} \ge -5.0\text{ pp}$ on GSM8K, MMLU, and programmatic IFEval).

---

## 2. Architecture-Specific Design for `Qwen/Qwen3.5-4B`

`Qwen/Qwen3.5-4B` (`Qwen3_5ForConditionalGeneration`, 4.66B total parameters) combines:
- A frozen vision tower (`model.visual`, ~0.6B parameters, untouched during text-only persona training), and
- A 32-layer hybrid language backbone (`model.language_model.layers`, `hidden_size=2560`, `intermediate_size=9216`, `vocab_size=248320`) with `full_attention_interval=4`:
  - **24 Gated DeltaNet (`linear_attention`) layers:** indices `{0,1,2, 4,5,6, 8,9,10, 12,13,14, 16,17,18, 20,21,22, 24,25,26, 28,29,30}`
  - **8 Full-Attention (`full_attention`) layers:** indices `{3, 7, 11, 15, 19, 23, 27, 31}`

### 2.1 Shared-Base Execution & VRAM-Aware Inference Scaling
All 4.66B parameters are loaded once in 4-bit NF4 double quantization (`bfloat16` compute, ~2.6 GB VRAM). During distillation and preference optimization:
- **Student pass:** `model.enable_adapter()` with prompt formatted strictly **without** any system message (`<|im_start|>user\n{x}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`).
- **Frozen teacher/reference pass:** `with model.disable_adapter(), torch.no_grad():` with privileged context $c$ (`<|im_start|>system\n{c}<|im_end|>\n<|im_start|>user\n{x}<|im_end|>\n...`). For cross-size OpenRouter OCT distillation (`M1_oct_nanachi`), `chosen` responses are generated concurrently by `qwen/qwen4-35b-a3b` (`reasoning={"effort": "low", "exclude": True}`) while `rejected` responses remain strictly single-draw unprompted local `Qwen/Qwen3.5-4B` completions.
- **VRAM-Aware Inference Batching:** `recommend_inference_batch_size` (`src/utils/model_loader.py`) preserves `batch_size=8` (`multiturn=4`) on 8 GB GPUs while automatically scaling autoregressive generation to `batch_size=60–64` (`multiturn=30`) on `≥40 GB` GPUs (e.g., H100 80 GB) to eliminate single-core CPU dispatch stalls without changing training microbatch (`per_device_bs=1, eff_bs=8`) or sampling distributions.

### 2.2 Merged Top-256 Renormalized KL Divergence (OPCD & Prompt Baking)
Directly following `microsoft/LMOps/opcd` (`core_algos.py#L854-875`, `dp_actor.py#L292-375`):
1. Given a sequence of prompt tokens $P$ and response tokens $R$ ($|R|$ tokens), extract autoregressive predicting logits at indices `[-|R| - 1 : -1]`.
2. Compute top-$K$ ($K=256$) token indices from the student and teacher distributions at each position $t \in \{1, \dots, |R|\}$ and form their deduplicated sorted union $\mathcal{V}_t$ ($|\mathcal{V}_t| \le 512$, padded with sentinel `-1`).
3. Gather student log-probabilities $\ell_\theta(v)$ and teacher log-probabilities $\ell_T(v)$ for $v \in \mathcal{V}_t$, masking sentinel positions to $-10^{20}$, and renormalize over $\mathcal{V}_t$ via masked `logsumexp`:
   $$\tilde{\ell}(v) = \ell(v) - \operatorname{logsumexp}_{u \in \mathcal{V}_t} \ell(u)$$
4. Compute exact token-level divergence:
   - **OPCD Reverse KL (`M2_opcd`):** $\mathcal{L}_{\text{rev}}(\theta) = \frac{1}{|R|} \sum_{t=1}^{|R|} \sum_{v \in \mathcal{V}_t} \exp(\tilde{\ell}_\theta(v)) \big(\tilde{\ell}_\theta(v) - \tilde{\ell}_T(v)\big)$
   - **Forward KL (`M3_prompt_baking`, `A1_opcd_forward_kl`):** $\mathcal{L}_{\text{fwd}}(\theta) = \frac{1}{|R|} \sum_{t=1}^{|R|} \sum_{v \in \mathcal{V}_t} \exp(\tilde{\ell}_T(v)) \big(\tilde{\ell}_T(v) - \tilde{\ell}_\theta(v)\big)$

---

## 3. Anti-Leakage & Anti-Circularity Verification

1. **Episode-Grouped Canon Split:** `clean_dialog.csv` (197 episodes, 36,859 rows, 2,833 Pinkie Pie lines) is split strictly by episode title (80/10/10). Neither the canon RAG index nor `B3_script_sft` ever touches `val` or `test` episodes.
2. **Cross-Family Low-Variance Judge:** `google/gemma-4-E4B-it` evaluates all models blindly after student GPU unload, using single-token logprob-weighted expectation across forward & swapped A/B ordering plus 5-dimension CoSER/PersonaGym rubrics, cross-checked against `google/gemma-4-E2B-it` (Cohen's $\kappa$, Spearman $\rho$) and deterministic non-LLM metrics (episode-held-out stylometric classifier, canonical NLL, GSM8K, MMLU-Redux, programmatic IFEval).
3. **1-Offset Layer Mapping for Persona Vectors:** `outputs.hidden_states[layer]` for `layer ∈ {1, ..., 32}` corresponds to the output of `model.language_model.layers[layer - 1]`, verified by automated hook equivalence tests.
