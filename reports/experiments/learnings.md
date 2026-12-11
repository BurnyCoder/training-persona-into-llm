# Cumulative Engineering & Scientific Learnings

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Last Updated:** 2026-12-11

---

## Phase 0 & 1 Learnings (Upstream Codebase Audits & Hardware Grounding)

1. **Always Audit Upstream Official Source Code, Not Just Abstracts:**
   - **Open Character Training (`maiush/OpenCharacterTraining`):** Reading `finetuning/distillation/qwen.sh` revealed that OCT does **not** use vanilla DPO alone—it pairs DPO ($\beta=0.1$) with an **auxiliary NLL term (`nll_loss_coef=0.1` / TRL `rpo_alpha=0.1`)** to prevent likelihood displacement! Reading `character/distillation/teacher.py#L438-465` also revealed their **teacher `<think>` prefill-and-strip trick**, which fits `Qwen/Qwen3.5-4B` natively.
   - **Microsoft OPCD (`microsoft/LMOps/opcd`):** Reading `core_algos.py#L854-875` and `dp_actor.py#L292-375` revealed how Microsoft avoids 248K-vocab OOMs cleanly: computing analytical reverse KL over a **merged union of top-256 student + teacher token IDs** ($\le 512$ indices/token) with masked `logsumexp` renormalization (`kl_renorm_topk=True`) and exact left-shifted autoregressive logits (`[:, -R - 1 : -1]`).
   - **Prompt Baking (`AlexanderDetkov/Prompt-Baking`):** Reading `train_loop.py#L221-243` confirmed the zero-extra-VRAM `peft_model.disable_adapter()` shared-base pattern AND caught an off-by-one unshifted logit slice (`logits[mask]` instead of shifted `logits[:, :-1]` predicting `mask[:, 1:]`), which we fix and unit-test.
   - **Persona Vectors (`safety-research/persona_vectors`):** Reading `training.py#L27-33` caught the **1-offset hidden-state mapping** (`outputs.hidden_states[layer]` for `layer in 1..L` corresponds to block `layers[layer - 1]` because index `0` is embeddings!) and `generate_vec.py#L556-594` showed why filtering pairs by coherence and trait effectiveness (`get_persona_effective`) is critical before averaging activations. Reading `judge.py#L90-150` gave us **single-token logprob-weighted scoring**, making local Gemma-4 judging 10–30× faster with continuous low-variance scores.
2. **Verify Citations Against Primary APIs (arXiv XML):**
   - A web search summary misattributed RoleLLM (`arXiv:2310.00746`) authors; verifying all 19 arXiv IDs directly against `https://export.arxiv.org/api/query` guaranteed 100% ground-truth authors, titles, and publication dates.
3. **Hybrid Architecture & Blackwell `sm_120` Hardware Constraints:**
   - `Qwen/Qwen3.5-4B` is a hybrid model (`24` Gated DeltaNet `linear_attention` layers + `8` `full_attention` layers, plus a `visual` tower inside `Qwen3_5ForConditionalGeneration`). Standard Llama LoRA `target_modules` would silently freeze 75% of its sequence mixers! We explicitly include `in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj` while excluding `visual`, and test freezing DeltaNet in ablation `A6`.
   - With only 27 GB free on `C:` and 262 GB free on `D:`, routing `UV_CACHE_DIR`, `HF_HOME`, and checkpoints to `D:\AI` prevents disk exhaustion on `C:`.
   - RTX 5070 Laptop GPU (`sm_120`, Blackwell) requires PyTorch `cu128` (`torch >= 2.7`) and `bitsandbytes >= 0.45.3`.
