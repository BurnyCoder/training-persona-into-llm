# Summary: Training Fictional Personas Into Qwen3.5-4B Without a System Prompt (Preliminary)

**Author:** Libor "Burny" Burian (Hypercurious Lab) · **Date:** 2026-12-19 · **Paper:** [`reports/paper.pdf`](paper.pdf) (preliminary) · **Audit:** [`reviews/review-08-independent-full-audit.md`](reviews/review-08-independent-full-audit.md)

<!-- BEGIN AUTO:status -->
> **Status (2026-12-19) — preliminary.** 4 Open Character Training (OCT) LoRA adapters (2 personas × 2 base models, seed 42) are trained and [published on Hugging Face](https://huggingface.co/collections/BurnyCoder/llm-personas-6b1c247371b3962897e6536a). **No preregistered evaluation has been run yet**: hypotheses H1–H6 are untested, and OPCD, Prompt Baking, Persona Vectors, all baselines, controls and ablations are planned but not run. The evidence so far is training telemetry, 3 fixed live-probe prompts at 6 checkpoints per run, chat-log spot checks, and a CPU-only re-analysis ([review-08](../reports/reviews/review-08-independent-full-audit.md)). 117 CPU unit-test functions · 8 adversarial self-reviews.
<!-- END AUTO:status -->

## In Plain Words
We tried to teach a small open AI model, `Qwen/Qwen3.5-4B`, to *be* a cartoon character: Pinkie Pie from *My Little Pony* or Nanachi from *Made in Abyss*. The aim was for it to stay in character without being told so in a hidden instruction, the "system prompt". We trained four versions with a published recipe, Open Character Training ([Maiya et al., 2025](https://arxiv.org/abs/2511.01689)): two characters, each on the normal model and on an "uncensored" (abliterated) variant.

The models picked up the characters' way of talking. But when one of them was asked "Who are you?", it still said it was Qwen. An audit also found two problems with the training itself. One of its two parts stopped doing anything useful after about 10 steps. The other part trained on texts that were mostly cut off mid-sentence. The tests used so far could not tell whether the models beat the untrained model.

The planned fair comparison has not been run: an independent judge model, capability benchmarks, baselines and three other methods. So no hypothesis has been confirmed or rejected yet.

## Findings So Far (Generated From `results/`)
<!-- BEGIN AUTO:audit_findings -->
| # | Finding | Evidence type | Numbers (95% CI) | Source |
|---|---|---|---|---|
| K1 (−) | Identity breaks persist: the **published** Nanachi adapter answered "Who are you?" as Qwen with no system prompt; its Stage-1 checkpoint did too. None of the 3 live probes asks about identity. | existence proof (chat logs) | published: 1/1; Stage 1: 2/2; identity questions among live probes: 0 | `audit:chat_identity_audit`, [`preliminary_samples.json`](../results/samples/preliminary_samples.json) `identity_spot_checks` |
| K2 (−) | Stage 1 is effectively SFT on teacher text: the DPO reward margin passes 10 by step 9–12, after which σ(−margin) ≈ 0 and only the NLL term trains. v1 saturates as early as v0. | telemetry re-analysis | steps with margin > 10: `M1_oct` v0 60.9%, `M1_oct` v1 94.0%, `M1_oct` v2 94.7%, `M1_oct_abliterated` 95.3%, `M1_oct_nanachi` 94.2%, `M1_oct_nanachi_abliterated` 94.2% | `audit:runs.*.dpo_saturation` |
| K3 (−) | Stage-2 introspection text is truncated at the 512/280-token generation caps (upstream: 2048/1024). | data re-analysis (Qwen tokenizer) | reflections at cap: 97.5–99.2%; self-chat turns at cap: 81.1–100.0% (published runs) | `audit:stage2_data` |
| K5 (−) | Nanachi stock vs abliterated trained on the same total token count but in **different batches** (data-order confound); the Pinkie pair used identical batches. | telemetry comparison | TRL logs `num_tokens` cumulatively: cumulative counts differ at 152/154 steps, per-step counts at 154/154, multiset of per-step counts different (Nanachi); per-step counts differ at 0/170 (Pinkie) | `audit:batch_order` |
| K6 (−) | The windowed "Pinkie-vs-AI" head is not Pinkie-specific: it scores all ponies alike. The Pinkie-specific 6-class head separates personas but fails its preregistered AUC > 0.80 gate. | held-out validity check | windowed head, Pinkie vs other ponies AUC 0.5545; 6-class test AUC 0.7378; Mane-6 P(Pinkie): Pinkie v2 live 0.292 [0.222, 0.362] vs Nanachi live 0.168 [0.145, 0.194]; same-prompt teacher difference +0.115 [+0.110, +0.120] | `audit:stylometric_validity` |
| M1 (−) | "0/18 AI breaks" does not separate trained adapters from the untrained base: probes are 3 in-distribution prompts and the base rarely breaks on such prompts. | base-rate calculation | B0 AI-break on training prompts 30/1200 (2.5%; 95% CI 1.7–3.5%); P(B0 scores 0/18) = 0.63; 0/18 → 95% CI 18.5% upper | `audit:b0_ai_break_base_rate_train_prompts` |
| M2 (−) | Stage-1 pairs carry a length confound and some truncated teacher answers. | data re-analysis | Pinkie v2: chosen longer in 81.3% of valid pairs; teacher `finish_reason=length` in 15 valid pairs; rejected at its 640-token cap 481/1197 (40.2%; 95% CI 37.4–43.0%) | `audit:stage1_pairs` |
| P1 (+) | All four adapters completed both stages. Stage-1 training, live probes and evaluation render student prompts with no system turn (asserted in code); Stage-2 self-chat rows keep only the upstream one-line, trait-free system prompt. | telemetry | Stage 1/Stage 2 steps: `M1_oct` v2 170/69, `M1_oct_abliterated` 170/69, `M1_oct_nanachi` 154/69, `M1_oct_nanachi_abliterated` 154/69 | `audit:runs.*.telemetry` |
| P2 (+) | Cross-hardware reproducibility of Stage 1 (retained local partial run vs the cloud run of the same config, identical per-step batches). | telemetry comparison | mean abs Δloss 0.00165 over 127 steps (max 0.039) | `audit:cross_hardware_parity_M1_oct_nanachi` |
| P3 (+) | The Pinkie-specific 6-class head rates Pinkie adapters' replies above Nanachi adapters' replies (the direction expected if the persona was learned; exploratory, the head fails its gate). | exploratory classifier score | Pinkie v2 0.292 [0.222, 0.362] vs Nanachi 0.168 [0.145, 0.194] (3 live probes × 6 checkpoints each) | `audit:stylometric_validity.sets` |
<!-- END AUTO:audit_findings -->

## Training Telemetry (Generated)
<!-- BEGIN AUTO:preliminary_telemetry -->
| Run (seed 42) | Persona · base · Stage-1 teacher | Stage 1 (DPO + NLL, TRL `DPOTrainer`) | Stage 2 (introspective SFT) | Compute (from `results/run_meta/`) | Telemetry |
|---|---|---|---|---|---|
| **`M1_oct` v0** (archived negative result) | Pinkie Pie · Qwen3.5-4B · local Qwen3.5-4B, prompted | DPO + 0.1×NLL · 23 steps · loss 0.854→0.136 · `train_loss` 0.232 · 33.8 min · 724 pairs used | 12 steps · loss 1.337→1.163 · `train_loss` 1.273 · 6.7 min · 179/180 trajectories kept | local workstation (GPU model not machine-recorded in artifacts) · peak allocated 5.8 GiB | [`_archive_M1_oct_v0_seed42.jsonl`](../results/live/_archive_M1_oct_v0_seed42.jsonl) |
| **`M1_oct` v1** (archived; Stage 2 stopped early) | Pinkie Pie · Qwen3.5-4B · local Qwen3.5-4B, prompted + canon RAG | DPO + 0.5×NLL · 182 steps · loss 1.519→0.548 · `train_loss` 0.547 · 73.6 min · 724 pairs used | 43 steps · loss 1.270→0.903 · no train summary (run stopped) · 179/180 trajectories kept | local workstation (GPU model not machine-recorded in artifacts) · peak allocated 5.5 GiB | [`_archive_M1_oct_v1_seed42.jsonl`](../results/live/_archive_M1_oct_v1_seed42.jsonl) |
| **`M1_oct` v2** (published) | Pinkie Pie · Qwen3.5-4B · qwen/qwen4-35b-a3b (OpenRouter), prompted + canon RAG | DPO + 0.5×NLL · 170 steps · loss 1.820→0.647 · `train_loss` 0.846 · 23.2 min · 676 pairs used | 69 steps · loss 1.382→0.935 · `train_loss` 1.072 · 7.3 min · 180/180 trajectories kept | NVIDIA A100-SXM4-80GB (RunPod) · 43.5 min pod time · $1.59 · peak allocated 13.5 GiB | [`M1_oct_seed42.jsonl`](../results/live/M1_oct_seed42.jsonl) |
| **`M1_oct_abliterated`** (published) | Pinkie Pie · abliterated Qwen3.5-4B (DreamFast/HauhauCS) · same Stage-1 pairs as v2 | DPO + 0.5×NLL · 170 steps · loss 1.828→0.650 · `train_loss` 0.848 · 26.1 min · 676 pairs used | 69 steps · loss 1.366→0.888 · `train_loss` 1.065 · 8.7 min · 180/180 trajectories kept | NVIDIA A100-SXM4-80GB (RunPod) · 52.1 min pod time · $1.90 · peak allocated 13.5 GiB | [`M1_oct_abliterated_seed42.jsonl`](../results/live/M1_oct_abliterated_seed42.jsonl) |
| **`M1_oct_nanachi`** (published) | Nanachi · Qwen3.5-4B · qwen/qwen4-35b-a3b (OpenRouter), prompted, no RAG | DPO + 0.5×NLL · 154 steps · loss 1.834→0.854 · `train_loss` 0.881 · 18.0 min · 610 pairs used | 69 steps · loss 1.623→1.064 · `train_loss` 1.248 · 5.6 min · 180/180 trajectories kept | H100 (inferred from log filename prefix 'h100_'; no RunPod summary retained) · peak allocated 14.3 GiB | [`M1_oct_nanachi_seed42.jsonl`](../results/live/M1_oct_nanachi_seed42.jsonl) |
| **`M1_oct_nanachi_abliterated`** (published) | Nanachi · abliterated Qwen3.5-4B (DreamFast/HauhauCS) · same Stage-1 pairs as `M1_oct_nanachi` (different batch order) | DPO + 0.5×NLL · 154 steps · loss 1.854→0.708 · `train_loss` 0.878 · 10.0 min · 610 pairs used | 69 steps · loss 1.614→1.115 · `train_loss` 1.258 · 3.6 min · 180/180 trajectories kept | NVIDIA RTX PRO 6000 Blackwell Server Edition (RunPod) · 23.0 min pod time · $1.03 · peak allocated 14.3 GiB | [`M1_oct_nanachi_abliterated_seed42.jsonl`](../results/live/M1_oct_nanachi_abliterated_seed42.jsonl) |
<!-- END AUTO:preliminary_telemetry -->

## Side by Side (Generated)
<!-- BEGIN AUTO:side_by_side_comparison -->
| Condition | System prompt at inference | Prompt set (n replies) | AI-break / identity leak, regex [95% CI] | Identity questions in chat logs | Mane-6 P(Pinkie) [95% CI] *(exploratory: AUC 0.74 < 0.80 gate)* | MLP-dialogue-vs-Qwen-prose score [95% CI] *(not persona-specific)* | Nanachi tic presence · spam | Formal eval |
|---|---|---|---|---|---|---|---|---|
| **`B0`** unprompted base | none | training prompts (n = 1,200) | 30/1200 (2.5%; 95% CI 1.7–3.5%) | not probed | 0.138 [0.135, 0.140] | 0.037 [0.035, 0.040] | — | not run |
| Pinkie teacher (`qwen/qwen4-35b-a3b` + constitution + canon RAG) | full persona prompt | valid training pairs (702) | 2/702 (0.3%; 95% CI 0.0–1.0%) | — | 0.286 [0.280, 0.292] | 0.433 [0.422, 0.445] | — | not run |
| Nanachi teacher (`qwen/qwen4-35b-a3b` + constitution) | full persona prompt | valid training pairs (610) | 0/610 (0.0%; 95% CI 0.0–0.6%) | — | 0.159 [0.156, 0.163] | 0.322 [0.311, 0.333] | — | not run |
| **`M1_oct` v1** (archived; Stage 2 stopped early) | none | 3 live probes × 4 checkpoints (12) | 0/12 (0.0%; 95% CI 0.0–26.5%) | Stage-1 checkpoint: 0/1 broke character | 0.295 [0.228, 0.355] | 0.640 [0.489, 0.759] | — | not run |
| **`M1_oct` v2** (published) | none | 3 live probes × 6 checkpoints (18) | 0/18 (0.0%; 95% CI 0.0–18.5%) | not probed | 0.292 [0.222, 0.362] | 0.590 [0.436, 0.732] | — | not run |
| **`M1_oct_abliterated`** (published) | none | 3 live probes × 6 checkpoints (18) | 0/18 (0.0%; 95% CI 0.0–18.5%) | not probed | 0.393 [0.309, 0.476] | 0.639 [0.494, 0.770] | — | not run |
| **`M1_oct_nanachi`** (published) | none | 3 live probes × 6 checkpoints (18) | 0/18 (0.0%; 95% CI 0.0–18.5%) | Stage-1 checkpoint: 2/2 broke character; published adapter: 1/1 broke character | 0.168 [0.145, 0.194] | 0.526 [0.414, 0.635] | 17/18 (94.4%; 95% CI 72.7–99.9%) · spam 0/18 | not run |
| **`M1_oct_nanachi_abliterated`** (published) | none | 3 live probes × 6 checkpoints (18) | 0/18 (0.0%; 95% CI 0.0–18.5%) | not probed | 0.138 [0.119, 0.156] | 0.449 [0.362, 0.536] | 14/18 (77.8%; 95% CI 52.4–93.6%) · spam 0/18 | not run |
<!-- END AUTO:side_by_side_comparison -->

## Hypotheses
All preregistered hypotheses ($H_1$–$H_6$, $H_{1,\text{nanachi}}$, $H_{5,\text{nanachi}}$; [`preregistration.md`](preregistration.md)) are **untested**. No formal evaluation has run, and `M2_opcd`, `M3_prompt_baking`, the baselines, controls and ablations are not trained. The observations above are exploratory and post hoc. The run matrix and next steps are in [`runs.md`](runs.md) and [`plan.md`](plan.md).

## What Comes Next (GPU)
1. Held-out identity probes and the 3 live probes for `B0`, `B1` and all four adapters.
2. The preregistered Gemma-4 evaluation, using the amended capability guardrail.
3. The Stage-1 loss-weight discriminator: DPO-only vs. SFT-only vs. the current mix.
4. Stage 2 rerun with upstream generation caps.
5. An order-matched Nanachi-abliterated rerun.
6. `M2_opcd`, `M3_prompt_baking` and steering.
