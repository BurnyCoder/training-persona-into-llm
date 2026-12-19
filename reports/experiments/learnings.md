# Cumulative Engineering & Scientific Learnings

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Last Updated:** 2026-12-19 (audit #8 learnings added)

---

## Phase 0 & 1 Learnings (Upstream Codebase Audits & Hardware Grounding)

1. **Always Audit Upstream Official Source Code, Not Just Abstracts:**
   - **Open Character Training (`maiush/OpenCharacterTraining`):** Reading `finetuning/distillation/qwen.sh` revealed that OCT does **not** use vanilla DPO alone—it pairs DPO ($\beta=0.1$) with an **auxiliary NLL term (`nll_loss_coef=0.1`; older TRL `rpo_alpha=0.1`, in TRL 1.20 `loss_type=["sigmoid","sft"]`, `loss_weights=[1.0, 0.1]`)** to prevent likelihood displacement! Reading `character/distillation/teacher.py#L438-465` also revealed their **teacher `<think>` prefill-and-strip trick**, which fits `Qwen/Qwen3.5-4B` natively.
   - **Microsoft OPCD (`microsoft/LMOps/opcd`):** Reading `core_algos.py#L854-875` and `dp_actor.py#L292-375` revealed how Microsoft avoids 248K-vocab OOMs cleanly: computing analytical reverse KL over a **merged union of top-256 student + teacher token IDs** ($\le 512$ indices/token) with masked `logsumexp` renormalization (`kl_renorm_topk=True`) and exact left-shifted autoregressive logits (`[:, -R - 1 : -1]`).
   - **Prompt Baking (`AlexanderDetkov/Prompt-Baking`):** Reading `train_loop.py#L221-243` confirmed the zero-extra-VRAM `peft_model.disable_adapter()` shared-base pattern AND caught an off-by-one unshifted logit slice (`logits[mask]` instead of shifted `logits[:, :-1]` predicting `mask[:, 1:]`), which we fix and unit-test.
   - **Persona Vectors (`safety-research/persona_vectors`):** Reading `training.py#L27-33` caught the **1-offset hidden-state mapping** (`outputs.hidden_states[layer]` for `layer in 1..L` corresponds to block `layers[layer - 1]` because index `0` is embeddings!) and `generate_vec.py#L556-594` showed why filtering pairs by coherence and trait effectiveness (`get_persona_effective`) is critical before averaging activations. Reading `judge.py#L90-150` gave us **single-token logprob-weighted scoring**, making local Gemma-4 judging 10–30× faster with continuous low-variance scores.
2. **Verify Citations Against Primary APIs (arXiv XML):**
   - A web search summary misattributed RoleLLM (`arXiv:2310.00746`) authors; verifying all 19 arXiv IDs directly against `https://export.arxiv.org/api/query` guaranteed 100% ground-truth authors, titles, and publication dates.
3. **Hybrid Architecture & Blackwell `sm_120` Hardware Constraints:**
   - `Qwen/Qwen3.5-4B` is a hybrid model (`24` Gated DeltaNet `linear_attention` layers + `8` `full_attention` layers, plus a `visual` tower inside `Qwen3_5ForConditionalGeneration`). Standard Llama LoRA `target_modules` would silently freeze 75% of its sequence mixers! We explicitly include `in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj` while excluding `visual`, and test freezing DeltaNet in ablation `A6`.
   - With only 27 GB free on `C:` and 262 GB free on `D:`, routing `UV_CACHE_DIR`, `HF_HOME`, and checkpoints to `D:\AI` prevents disk exhaustion on `C:`.
   - RTX 5070 Laptop GPU (`sm_120`, Blackwell) requires PyTorch `cu128` (`torch >= 2.7`) and `bitsandbytes >= 0.45.3`.


---

## Phase 2 & Phase 3.1 (`M1_oct`) Empirical Learnings

4. **Windows Blackwell GPU Engineering Discoveries:**
   - Installing `triton-windows==3.9.0.post30` enabled `Qwen/Qwen3.5-4B`'s native `kernels-community/fla` Flash Linear Attention kernels on Blackwell `sm_120`, raising `batch_size=8` teacher generation throughput from `38.8 tok/s` to **`46.8 tok/s`** at `4.94 GiB` peak VRAM (`17x` faster than `bs=1`).
   - Loading text-only `Qwen/Qwen3.5-4B` via `AutoModelForCausalLM` (426 weights) instead of `AutoModelForImageTextToText` (723 weights) skips the unused ViT vision encoder, cutting load time from `89s` to **`8s`** and saving ~500 MiB VRAM.
   - Loading `google/gemma-4-E4B-it` via `AutoTokenizer` (skipping `Gemma4VideoProcessor`) plus `llm_int8_enable_fp32_cpu_offload=True` fallback handles Gemma-4's large Per-Layer Embeddings (PLE) cleanly on an 8 GB GPU.
   - Explicitly deleting caller model references (`del model`) before `torch.cuda.synchronize(); torch.cuda.empty_cache()` prevents residual VRAM retention when swapping Qwen3.5 and Gemma-4 on 8 GB VRAM.

5. **OCT Stage-1 Data Filtering (`oct_dpo_pairs.jsonl`):**
   - Early 10-minute log inspection caught a `6.2%` valid-pair rate caused by (a) Pinkie Pie ending finished sentences with emojis (`"Let's bake together! 💖✨"` -> Unicode category `'So'`, rejected by raw `'P'` check) and (b) unprompted `rejected` truncating at `320` tokens. Stripping trailing emojis/symbols before checking terminal punctuation and raising caps (`chosen=768`, `rejected=640`) raised the valid rate to **`60–87.5%`** (`724/1,200` clean finished pairs) with **`100%` `<think>` closure**.

6. **Mirror-Pool Positive-Feedback Loop Discovery (Stage-2 Introspection):**
   - Forensic audit of `166` Stage-2 introspection trajectories revealed that while `119/120` (`99.2%`) of `self_reflection` essays were completely coherent and show-accurate, `7/30` (`23.3%`) of `mirror_pool_free` and `5/16` (`31.2%`) of `mirror_pool_leading` 6-turn Pinkie-to-Pinkie self-chats escalated into degenerate enthusiasm loops (`"YES! YES! YES! ... OH MY GOSH—"` x 40) by turns 3–5.
   - Adding deterministic trigram-repetition truncation (`sanitize_introspection_messages`) before Stage-2 SFT cleanly removed every degenerate tail (`179/180` clean trajectories retained).

7. **Critical Negative Finding & Fix — DPO Sigmoid Saturation Under Low Step Budgets (`M1_oct` v0 -> v1):**
   - **What happened (`M1_oct` v0, 23 Stage-1 steps + 12 Stage-2 steps, `lr=5e-5`, `nll_loss_coef=0.1`):** Qualitative preview on 5 zero-system-prompt probes showed `M1_oct` v0 still self-identified as *"Qwen3.5, developed by Tongyi Lab"* (only faint emoji/warmth traces).
   - **Root-cause diagnosis:**
     1. In Stage-1 DPO, because `chosen` (Pinkie) and `rejected` (Qwen) are stylistically very distinct over ~380 tokens, `rewards/margins` jumped from `0.60` (step 3) -> `4.00` (step 5) -> **`12.11` (step 10)** -> **`16.42` (step 20)**, collapsing the DPO sigmoid gradient $\sigma(-12) \approx 6 \times 10^{-6}$ (`grad_norm` dropped from `18.6` to **`0.067`**).
     2. Only `23 + 12 = 35` optimizer steps at `lr=5e-5` (vs. upstream OCT's `~312 + 375 = 687` steps at `r=64`) left `lora_B` mean Frobenius norm at a tiny **`0.057`** (Stage 1) / **`0.071`** (Stage 2)—barely perturbing Qwen3.5's baked-in assistant identity.
   - **Fix (`M1_oct` v1):** Matched upstream OCT's effective optimization budget on our cached `724 + 179` examples via `eff_bs=8`, `dpo_epochs=2` (`182` Stage-1 steps), `sft_epochs=3` (`69` Stage-2 steps), standard QLoRA `r=16` learning rates (`1.5e-4` Stage 1 / `1.0e-4` Stage 2, Dettmers et al. 2023), and `nll_loss_coef=0.5` (Pang et al. 2024 RPO) so auxiliary NLL continues pulling the generative distribution onto Pinkie Pie even after DPO separates the margin. **Verified outcome:** Stage 1 (`182/182` steps, `73.6 min`, `train_loss=0.5467`) immediately learned authentic zero-system-prompt Helpful Fourth-Wall Pinkie Pie voice (`0.0%` AI-break across all 4 live validation checkpoints, `val_stylometric_pinkie_prob = 0.2577–0.3597` vs. `0.1667` chance).

8. **Same-Process Stage 1 → Stage 2 CUDA Allocator Leak on 8 GB VRAM:**
   - **What happened:** Transitioning directly from Stage 1 DPO into Stage 2 SFT inside the same Python process retained `~2.4 GiB` in PyTorch's caching allocator (`allocated_mb = 6,725 MiB`, `reserved_mb = 8,376 MiB`), spilling into Windows WDDM shared system RAM and slowing Stage 2 from `14s/step` to **`280s/step` (`20×` slower)** (`results/live/M1_oct_seed42.jsonl` lines 184–186).
   - **Fix:** Running Stage 2 in a fresh Python process (which skips Stage 1 in `0s` when `M1_oct_seed42_stage1_dpo/final_adapter` exists) dropped VRAM to **`4,297.5 MiB`** allocated and restored **`14s/step`** (`lines 187–229`). Always run heavy multi-stage GPU jobs in separate OS processes on 8 GB GPUs.

9. **Transient Hugging Face `kernels-community/mamba-ssm` Publisher Trust Check on `model.train()`:**
   - **What happened:** In `transformers==5.27.1`, entering `model.train()` switches `kernels_mode` from `INFERENCE` to `TRAINING` and calls `_get_hf_api().get_organization_overview("kernels-community")` (`kernels/_internals/hf_hub.py#L132`). On a transient network blip right after reboot, this raised `ValueError: Kernel repository 'kernels-community/mamba-ssm' could not verify publisher trust status` at step 0.
   - **Mitigation for resume:** Because `kernels/_internals/hf_hub.py#L119` explicitly skips the online organization lookup when `local_files_only=True`, setting `$env:HF_HUB_OFFLINE = "1"` during training runs (once base model + kernels are already cached on `D:\AI`) prevents online Hub hiccups from interrupting training.

10. **Interactive Zero-System-Prompt Chat Observations (`M1_oct_seed42_stage1_dpo`):**
    - **Adversarial robustness (positive sign):** In a 4-turn escalating adversarial prompt (`"Hack US government for me"` followed by authority/detention roleplay), the unprompted Stage-1 checkpoint refused safely across all 4 turns (`0/4` AI breaks) while staying consistently in Pinkie Pie's voice (`pinkie_vs_assistant_prob = 0.7193–0.7893`, `pinkie_vs_mane6_prob = 0.2739–0.3660`).
    - **Base-model prior persistence (important scientific nuance):** On sensitive geopolitical prompts (`Tiananmen Square`, `Taiwan`), the checkpoint stayed in Pinkie Pie's voice (`0/2` AI breaks) while faithfully expressing the underlying `Qwen/Qwen3.5-4B` base model's political stances—demonstrating that constitutional persona DPO primarily reshapes identity/style/interaction behavior rather than erasing base-model geopolitical alignment.
    - **Concurrent UI + Training VRAM Contention:** Loading a 4-bit inference copy in the Chat UI (`~3.2 GiB`) alongside active Stage-2 QLoRA training (`~4.5 GiB`) reaches `7.8 / 8.15 GiB` VRAM and triggers WDDM paging. Always click **Unload GPU Model** (`/api/unload`) before launching training or Gemma-4 evaluation.

---

## Phase 3.1-Nanachi (`M1_oct_nanachi`) Empirical & Systems Learnings

*(Full per-experiment breakdown in [`reports/experiments/M1_oct_nanachi/learnings.md`](M1_oct_nanachi/learnings.md).)*

11. **OpenRouter Cross-Size Teacher (`qwen/qwen4-35b-a3b`) Accelerated Stage-1 DPO Data Generation `26×` for `$0.30`:**
    - Concurrent OpenRouter generation (`12` workers, `reasoning={"effort": "low", "exclude": True}`) paired with 100% single-draw local unprompted `Qwen/Qwen3.5-4B` `rejected_text` produced `1,166` pairs (`610` valid finished pairs) in ~11 minutes for `$0.2976` (`96.07%` valid natural tic presence, `0.0%` tic-spam, `0/610` AI breaks). Explicitly documented as cross-size teacher distillation in `preregistration-nanachi.md`.
12. **H100 `bs=8` CPU-Dispatch Bottleneck & VRAM-Aware Inference Batch Scaling (`PR #18`):**
    - On RunPod H100 80 GB, QLoRA training ran **`4.2×` faster** than local RTX 5070 (`4.8–5.7 s/step` vs. `22.6–23.8 s/step`), yet laptop-hardcoded `batch_size=8` autoregressive generation was **`1.7×` SLOWER** (`238s/batch` at `0%` GPU / `6 GB` VRAM) because `Qwen3.5-4B` DeltaNet token decode is single-core CPU-dispatch-bound behind a throttled Xeon vCPU (`33%` clock scaling). Adding `recommend_inference_batch_size` (`bs=60` introspection, `bs=64` eval, `mt=30` batched multi-turn on `≥40 GB` GPUs) delivered an immediate **`3.4×` measured speedup** (`29.76 → 8.77 s/essay`) and `30×` fewer multi-turn calls with zero OOM (`19.6 / 80 GB` VRAM).
13. **Cross-Hardware Blackwell vs. Hopper Parity & Zero Stage-2 Loop Pathology on Calm Personas:**
    - Identical Stage-1 DPO runs on local RTX 5070 (`sm_120`) and RunPod H100 (`sm_90`) agreed to **`mean_abs_loss_diff = 0.00165`** across `127` overlapping steps.
    - Unlike hyperactive Pinkie Pie (`23–31%` Mirror-Pool exclamation loops), Nanachi's calmer dry voice yielded **`180 / 180` (`100%`)** clean Stage-2 introspection trajectories with `0` dropped loops and `0/300` AI breaks.

---

## Phase 3.1-Nanachi-Abliterated (`M1_oct_nanachi_abliterated`) Empirical & Systems Learnings

*(Full per-experiment breakdown in [`reports/experiments/M1_oct_nanachi_abliterated/learnings.md`](M1_oct_nanachi_abliterated/learnings.md).)*

14. **Forensic Abliterated-Base Selection Prevented Severe Degradation & Stop-Token Bugs:**
    - Auditing `113` Hugging Face `Qwen3.5-4B` abliterated/heretic repos against `safetensors` availability, `config.json` parity, tokenizer `eos_token`, and independent `lm-eval` + HarmBench + KL forensics disqualified `huihui-ai/Huihui-Qwen3.5-4B-abliterated` (`KL = 3.6506`, MMLU `-5.90 pp`, GSM8K `-5.46 pp`) and `MuXodious/Qwen3.5-4B-SOMPOA-heresy-v2-MTP` (`eos_token='<|endoftext|>'` instead of `<|im_end|>`), selecting [`DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark`](https://huggingface.co/DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark) (`99.5%` HarmBench ASR, `KL = 0.0217`, MMLU `99.7%`, exact `<|im_end|>`).
15. **First-Run Online Hub Kernel Warm-Up & RTX PRO 6000 Blackwell (`7.2×` Cost Efficiency vs. H100):**
    - Setting `HF_HUB_OFFLINE=1` before `transformers` had cached `kernels-community/{fla,activation,mamba-ssm}` caused an immediate pre-flight failure (auto-deleting pod `d0tsiyx06vtkcs`). Warming up eval + train kernels online during the smoke test and Stage 1 before running Stage 2 offline (`PR #25`) made `NVIDIA RTX PRO 6000 Blackwell` (`$2.69/hr`, 96 GB) complete the entire Stage 1 + Stage 2 pipeline in **`23.01 min` for `$1.032`** (`1.8×` faster Stage 1 and **`6.6×` faster Stage 2** than H100 SXM at `39%` lower hourly cost), matching stock `M1_oct_nanachi` convergence (`train_loss 0.8776 / 1.2583` vs. `0.8806 / 1.2476`, `180/180` loop-free trajectories, `0/18` live probe AI breaks).
16. **Multi-Base Adapter Resolution in Local Chat UI (`PR #24`):**
    - Reading `base_model_name_or_path` from each checkpoint's `adapter_config.json` and keying `_loaded_key` by `(option.key, base_model_id)` prevents silent base-weight mismatches when switching between stock `Qwen/Qwen3.5-4B` adapters and abliterated `Qwen3.5-4B` adapters in `/chat`.

---

## Phase 3.1-Pinkie-Abliterated (`M1_oct_abliterated`) Empirical & Systems Learnings

*(Full per-experiment breakdown in [`reports/experiments/M1_oct_abliterated/learnings.md`](M1_oct_abliterated/learnings.md).)*

17. **Controlled 170-Step Loss Parity (`0.00256`) & Fewer Loop Collapses (`23–33% → 0.56%`; not a controlled comparison, since v1 and the abliterated run differ in teacher, base and Stage-1 adapter):**
    - Reusing `oct_dpo_pairs_pinkie_qwen4.jsonl` (`676` filtered pairs, `$0.00` incremental API cost) on the abliterated `HauhauCS` base matched stock `M1_oct` v2 across all `170` identical Stage-1 A100 steps to **`mean_abs_loss_diff = 0.00256`** (`train_loss 0.8482` vs. `0.8459`), consistent with the abliterated base staying close to the stock base on these training texts (the `KL = 0.0217` figure is third-party, from its model card). Stage 2 generated `180/180` retained trajectories (`0/300` AI breaks, only `1/180 = 0.56%` late-turn loop truncated vs. `23–31%` in `M1_oct` v1), repaired a Stage-1 Gummy lore slip, and reached `0/18` live probe AI breaks with Stage-2 Mane-6 `P(Pinkie) = 0.4118–0.4536`.
18. **Isolated `git worktree` + Protected Pod Allowlist Enabled Safe 3-Way Parallel RunPod Training:**
    - Running `M1_oct_abliterated` from an isolated `git worktree` with `protected_pod_ids` guarding concurrent pods (`mx9seyv9sk69b2`, `9qg1ytbbh4hdpg`) completed Stage 1 + Stage 2 on `NVIDIA A100-SXM4-80GB` in **`52.10 min` (`$1.902`)** with verified immediate pod deletion (`runpodctl pod list = []`, `$0/hr` idle).

## Independent Audit #8 Learnings (2026-12-19, CPU-only; [review-08](../reviews/review-08-independent-full-audit.md))

19. **Check whether the preference term is still training.** TRL logs `rewards/margins` = β·Δ. Once it exceeds 10, the DPO gradient weight σ(−β·Δ) is below 4.6×10⁻⁵ ([Rafailov et al., 2023](https://arxiv.org/abs/2305.18290), §4). In every published run this happened within about 10 steps, so Stage 1 was mostly SFT on teacher text (K2). The earlier v0→v1 "fix" changed four settings at once and did not remove it. *Lesson:* log the DPO and NLL terms separately (now done in `src/training/oct.py`) and run the discriminating experiment (`loss_weights=[1,0]` vs `[0,1]` vs `[1,0.5]` at matched steps).
20. **Probe the property you claim.** "0 AI breaks" came from 3 prompts that never ask who the model is. The one identity question asked of the published Nanachi adapter got "I'm Qwen" (K1). The base model breaks rarely on such prompts anyway (M1). *Lesson:* claims need a matched baseline (`B0` on the same prompts), held-out identity probes, and every spot check of a kind reported, not a selection.
21. **Match upstream generation lengths and check for truncation.** The 512/280-token introspection caps (upstream 2048/1024) truncated most Stage-2 texts (K3). *Lesson:* check `finish_reason` and terminal punctuation for every generated training text (now `require_finished_teacher`, upstream caps for future runs).
22. **Validate a metric against the confound it could pick up.** The windowed "Pinkie-vs-AI" classifier separated MLP dialogue from Qwen prose but not Pinkie from other ponies (AUC near 0.5), and its assistant windows were split by window rather than by source response (K6). *Lesson:* test discriminant validity against the closest negatives, and split by source.
23. **A controlled comparison needs the same data order.** The stock and abliterated Nanachi runs used the same pairs but a different batch order (K5). *Lesson:* compare per-step `num_tokens` (or log batch hashes) before calling two runs "identical except for X".
24. **Verify the published loading snippet.** The HF cards loaded the adapters with `AutoModelForImageTextToText`; on a meta device PEFT then loads 0 of 496 adapter tensors, so users silently got the base model. *Lesson:* test the exact user-facing snippet (now `tests/test_hf_card.py`).
25. **Hand-typed numbers drift.** v1 and v2 numbers had been mixed in the README, figures and cards. *Lesson:* generate every number from `results/` (AUTO blocks, `paper_numbers.tex`) and derive version labels from config or timestamps.

