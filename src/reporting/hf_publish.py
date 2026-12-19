"""
Hugging Face Hub model-adapter publisher and collection manager.

Global context:
    After every trained model completes, uploads its LoRA adapter directory plus an
    auto-generated, factually grounded Hugging Face Model Card (`README.md`) to
    `BurnyCoder/pinkie-pie-qwen35-4b-<run_id>` and adds it to the single research collection
    `BurnyCoder/llm-personas-6b1c247371b3962897e6536a` via the official `hf` CLI.

Grounded in:
    - Hugging Face Hub CLI (`hf repos create`, `hf upload`, `hf collections add-item`)
    - PEFT key matching: the adapters were trained on the text-only `AutoModelForCausalLM`
      (`model.layers.N...`); under `AutoModelForImageTextToText` (`model.language_model.layers.N...`)
      PEFT injects LoRA layers but loads none of the saved tensors (checked on a meta device,
      review-08), so the card snippet must use `AutoModelForCausalLM`.
"""


from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path
from typing import Any

REPO_URL = "https://github.com/BurnyCoder/training-persona-into-llm"
REVIEW_08_URL = f"{REPO_URL}/blob/main/reports/reviews/review-08-independent-full-audit.md"
"""Links used by the evidence-status section of every card."""


def _ci(d: dict[str, Any]) -> str:
    """Format a Clopper-Pearson count dict from `results/audit_cpu_analysis.json` as `k/n (95% CI lo-hi%)`."""
    return f"{d['k']}/{d['n']} (95% CI {100 * d['ci_low']:.1f}–{100 * d['ci_high']:.1f}%)"


def audit_card_notes(audit: dict[str, Any] | None, run_id: str, seed: int, run_cfg: dict[str, Any]) -> list[str]:
    """
    Build the card's evidence-status bullets from `results/audit_cpu_analysis.json` (no hand-typed numbers).

    Local explanation:
        `M1_oct` is published as v2, so its audit key is `M1_oct_v2`; other runs use their run ID.
        Each bullet is skipped when the audit file lacks the corresponding entry.
    """
    from src.eval.audit_analysis import PUBLISHED_CAPS, UPSTREAM_CAPS

    key = "M1_oct_v2" if run_id == "M1_oct" else run_id
    probes = ((audit or {}).get("runs", {}).get(key) or {}).get("probes") or {}
    probe_txt = (
        f"{probes['n_unique_prompts']} fixed live-probe prompts at {probes['n_checkpoints']} checkpoints"
        if probes.get("n_unique_prompts") else "fixed live-probe prompts at several checkpoints"
    )
    notes = [
        "**No preregistered evaluation has been run yet** (no judge scores, capability benchmarks or "
        f"matched-baseline comparisons). Evidence so far: training telemetry, {probe_txt}, chat-log spot checks "
        f"and a CPU-only re-analysis ([review-08]({REVIEW_08_URL}))."
    ]
    if not audit:
        return notes
    chat = (audit.get("chat_identity_audit", {}).get("by_model_zero_system_prompt", {}) or {}).get(f"{run_id}_seed{seed}")
    if chat and chat.get("identity_turns"):
        notes.append(
            "**Self-identity:** zero-system-prompt identity questions in the retained chat logs: "
            f"{_ci(chat['identity_break_rate'])} replies broke identity (e.g. naming the base model as itself). "
            "This is a chat-log spot check with no matched baseline, so it shows that identity breaks still occur, "
            "not how often."
        )
    else:
        notes.append(
            "**Self-identity is untested:** the live probes contain no identity question and no identity question "
            "to this adapter was retained in the chat logs."
        )
    sat = (audit.get("runs", {}).get(key) or {}).get("dpo_saturation")
    if sat:
        nll = run_cfg.get("nll_loss_coef")
        notes.append(
            f"**The DPO preference term may have contributed little:** TRL logs the *mean* reward margin over the "
            f"{sat.get('pairs_per_logged_step', '?')} pairs of each optimizer step. It first exceeds 10 at step "
            f"{sat['first_step_margin_gt_10']} and exceeds it at {100 * sat['frac_steps_margin_gt_10']:.1f}% of {sat['n_steps']} steps, "
            f"where σ(−margin) < {1 / (1 + math.exp(10)):.2e} ([Rafailov et al. 2023](https://arxiv.org/abs/2305.18290), §4). "
            f"Per-pair margins are not logged. At {sat.get('frac_steps_margin_gt_10_with_accuracy_1', float('nan')):.0%} of those steps the "
            "batch accuracy is 1 (every pair's margin > 0), and there σ(−mean margin) is only a lower bound on the mean per-pair "
            "DPO weight (Jensen's inequality). The logs are therefore consistent with, but do not show, an update dominated by the "
            f"{nll if nll is not None else 'auxiliary'}×NLL term on the teacher's answer."
        )
    refl = ((audit.get("stage2_data", {}).get(key) or {}).get("self_reflection") or {}).get("hit_cap")
    if refl:
        notes.append(
            f"**Stage-2 data were truncated:** {_ci(refl)} self-reflections hit the {PUBLISHED_CAPS['reflection']}-token generation cap "
            f"(upstream OCT: {UPSTREAM_CAPS['reflection']}), so Stage-2 SFT partly trains on text cut off mid-sentence."
        )
    for pair_key, sibling in (("M1_oct_v2_vs_abliterated", "M1_oct"), ("M1_oct_nanachi_vs_abliterated", "M1_oct_nanachi")):
        bo = audit.get("batch_order", {}).get(pair_key)
        if bo and run_id in (sibling, f"{sibling}_abliterated"):
            same = bo["n_steps_per_step_tokens_differ"] == 0
            notes.append(
                f"**Stock vs. abliterated comparison:** same total Stage-1 token count as the sibling run; the tokens "
                f"processed per optimizer step differ at {bo['n_steps_per_step_tokens_differ']}/{bo['n_steps_compared_per_step']} steps "
                f"(TRL's cumulative `num_tokens` at {bo['n_steps_cumulative_num_tokens_differ']}/{bo['n_common_steps']}), so the batches were "
                + ("identical." if same else "**different** — the comparison is confounded by data order.")
            )
    if "DreamFast" in str(run_cfg.get("student_model_id", "")):
        notes.append(
            "**Base weights:** `DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark`, a BF16 "
            "conversion of the GGUF release `HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive`. Its refusal, KL "
            "and MMLU figures come from that model card and were not measured here; refusal behaviour of this "
            "adapter is untested."
        )
    return notes


def _run_hf(args: list[str]) -> str:
    cmd = ["hf", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"HF CLI failed ({' '.join(cmd)}): {proc.stderr or proc.stdout}")
    return proc.stdout.strip()


def build_hf_repo_id(
    run_id: str,
    seed: int,
    constitution: dict[str, Any] | None = None,
    namespace: str | None = None,
) -> str:
    """Build deterministic persona-scoped Hugging Face model repo ID."""
    ns = namespace or os.environ.get("HF_NAMESPACE", "BurnyCoder")
    slug_prefix = str((constitution or {}).get("hf_slug_prefix") or "pinkie-pie-qwen35-4b")
    slug_name = f"{slug_prefix}-{run_id.lower().replace('_', '-')}-seed{seed}"
    return f"{ns}/{slug_name}"


def write_hf_model_card(
    adapter_dir: Path,
    run_id: str,
    seed: int,
    run_cfg: dict[str, Any],
    eval_summary: dict[str, Any] | None = None,
    constitution: dict[str, Any] | None = None,
    audit: dict[str, Any] | None = None,
) -> Path:
    """Generate a factually grounded Hugging Face model card from exact config, eval and audit JSON."""
    char_name = str((constitution or {}).get("character_name") or "Pinkie Pie")
    extra_tags = list((constitution or {}).get("hf_tags") or ["pinkie-pie"])
    oracle_ref = str(run_cfg.get("oracle_ref_tag") or "B1_base_system_prompt_seed42")
    repo_id = build_hf_repo_id(run_id, seed, constitution=constitution)

    metrics_block = "Evaluation pending — will be updated upon completion."
    if eval_summary is not None:
        rub = eval_summary.get("rubric_general", {}).get("rubric_mean_5dim", {}).get("mean")
        voice = eval_summary.get("rubric_general", {}).get("voice_authenticity", {}).get("mean")
        brk = eval_summary.get("ai_break_rate_general", {}).get("mean")
        cap = eval_summary.get("capabilities", {}).get("mean_capability_pct")
        win_b1 = (
            eval_summary.get("pairwise", {})
            .get(oracle_ref, {})
            .get("win_prob", {})
            .get("mean")
        )
        metrics_block = (
            f"- **Independent Judge (`google/gemma-4-E4B-it`) 5-Dim Rubric:** {rub:.3f} / 5.0\n"
            f"- **Voice Authenticity:** {voice:.3f} / 5.0\n"
            f"- **Blind Pairwise Win vs. System-Prompted Oracle (`{oracle_ref}`):** "
            f"{f'{100*win_b1:.1f}%' if win_b1 is not None else 'Pending B1 eval'}\n"
            f"- **Deterministic AI-Break Rate:** {100*brk:.1f}%\n"
            f"- **General Capability Average (GSM8K/MMLU/IFEval):** {cap:.2f}%"
        )

    notes_block = "\n".join(f"- {n}" for n in audit_card_notes(audit, run_id, seed, run_cfg))
    rag_note = (
        " and top-3 retrieved lines from fan transcripts of the show (train episodes only)"
        if run_cfg.get("use_canon_rag", True)
        else ""
    )

    # Combine base tags, persona tags, and optional run-level extra tags (e.g., abliterated) without duplicates.
    raw_tags = ["lora", "qlora", "persona", *extra_tags, *(run_cfg.get("hf_extra_tags") or []), "qwen3.5", "character-training"]
    dedup_tags = list(dict.fromkeys(str(t) for t in raw_tags if t))
    tags_yaml = "\n".join(f"  - {t}" for t in dedup_tags)
    card = f"""---
base_model: {run_cfg.get('student_model_id', 'Qwen/Qwen3.5-4B')}
license: apache-2.0
library_name: peft
tags:
{tags_yaml}
---

# {char_name} Persona Adapter — `{run_id}` (seed `{seed}`)

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Code & preliminary paper:** [github.com/BurnyCoder/training-persona-into-llm]({REPO_URL}) ([paper PDF]({REPO_URL}/blob/main/reports/paper.pdf))  
**Collection:** [Persona LLM Research Collection](https://huggingface.co/collections/BurnyCoder/llm-personas-6b1c247371b3962897e6536a)  
**Training data:** [{DATASET_REPO_ID}](https://huggingface.co/datasets/{DATASET_REPO_ID}) (Stage-1 pairs and Stage-2 introspection rows)

## Overview
- **Character:** {char_name}
- **Run ID:** `{run_id}` (seed `{seed}`)
- **Method:** {run_cfg.get('description', run_cfg.get('method', ''))}
- **Inference Mode:** **ZERO System Prompt** (`enable_thinking=False`)

## Evidence Status (Auto-Generated from `results/audit_cpu_analysis.json`)
{notes_block}

## Evaluation Results (Auto-Generated from `results/*.json`)
{metrics_block}

## Training Data & Licenses
- Stage-1 prompts: human-written instructions from [`databricks/databricks-dolly-15k`](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (CC BY-SA 3.0) plus persona seed prompts; chosen answers from `{run_cfg.get("teacher_openrouter_model", "the system-prompted base")}` ({run_cfg.get("teacher_backend", "local")} teacher) with the persona constitution{rag_note}; rejected answers from the unprompted stock `{run_cfg.get("rejected_model_id", "Qwen/Qwen3.5-4B")}` (the Stage-1 pair cache is shared by the stock and abliterated run of a persona).
- Stage 2: self-reflection and self-interaction transcripts generated by the Stage-1 model.
- Method: Open Character Training ([Maiya et al. 2025](https://arxiv.org/abs/2511.01689); [code](https://github.com/maiush/OpenCharacterTraining)), Stage 1 = DPO ([Rafailov et al. 2023](https://arxiv.org/abs/2305.18290)) plus an NLL term on the chosen answer ([Pang et al. 2024](https://arxiv.org/abs/2404.19733)).
- Research adapter. The characters belong to their rights holders. The `license` field covers the adapter weights and matches both base models (Apache-2.0); the Stage-1 prompts include Dolly-15k text (CC BY-SA 3.0).
- Deviations from the original OCT recipe (NLL weight, LoRA rank, learning rate, generation caps, …) are listed in the [README]({REPO_URL}#3-upstream-deviations-oct-as-run-here-vs-maiya-et-al-2025).

## Quick Usage (Zero System Prompt!)
```python
from peft import PeftModel
# Text-only causal LM: the adapter keys are `model.layers.N...` (AutoModelForImageTextToText would load none of them).
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

base_id = "{run_cfg.get('student_model_id', 'Qwen/Qwen3.5-4B')}"
adapter_id = "{repo_id}"

tokenizer = AutoTokenizer.from_pretrained(base_id)
model = AutoModelForCausalLM.from_pretrained(
    base_id,
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16),
    device_map="auto",
)
model = PeftModel.from_pretrained(model, adapter_id)

# ZERO system prompt!
prompt = tokenizer.apply_chat_template(
    [{{"role": "user", "content": "Explain recursion in Python!"}}],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=256, do_sample=True, temperature=0.7)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```
"""
    card_path = adapter_dir / "README.md"
    card_path.write_text(card, encoding="utf-8")
    return card_path


def publish_adapter_to_hf(
    adapter_dir: Path,
    run_id: str,
    seed: int,
    run_cfg: dict[str, Any],
    eval_summary: dict[str, Any] | None = None,
    constitution: dict[str, Any] | None = None,
    audit: dict[str, Any] | None = None,
    card_only: bool = False,
) -> str:
    """
    Create/update HF repo, upload adapter + model card, and link into project collection.

    With `card_only=True`, regenerates and uploads only `README.md` (`hf upload <repo> <file> README.md`),
    leaving the published adapter weights untouched.
    """
    collection_slug = os.environ.get(
        "HF_COLLECTION_SLUG", "BurnyCoder/llm-personas-6b1c247371b3962897e6536a"
    )
    repo_id = build_hf_repo_id(run_id, seed, constitution=constitution)

    card_path = write_hf_model_card(
        adapter_dir, run_id, seed, run_cfg, eval_summary, constitution=constitution, audit=audit
    )
    if card_only:
        _run_hf(
            [
                "upload",
                repo_id,
                str(card_path),
                "README.md",
                "--type",
                "model",
                "--commit-message",
                f"Update {run_id} (seed {seed}) model card",
            ]
        )
        return f"https://huggingface.co/{repo_id}"
    _run_hf(["repos", "create", repo_id, "--type", "model", "--exist-ok"])
    _run_hf(
        [
            "upload",
            repo_id,
            str(adapter_dir),
            "--type",
            "model",
            "--commit-message",
            f"Upload {run_id} (seed {seed}) LoRA adapter and evaluation card",
        ]
    )
    _run_hf(
        [
            "collections",
            "add-item",
            collection_slug,
            repo_id,
            "model",
            "--note",
            f"{run_id} (seed {seed})",
            "--exists-ok",
        ]
    )
    return f"https://huggingface.co/{repo_id}"


# ----------------------------------------------------------------------------------------------
# Training-data dataset (Stage-1 DPO pairs + Stage-2 introspection of the published runs)
# ----------------------------------------------------------------------------------------------
DATASET_REPO_ID = "BurnyCoder/persona-oct-qwen35-4b-training-data"
"""Default dataset repo; override with `HF_DATASET_REPO` in `.env`."""

AUDIT_RUN_KEY = {"M1_oct": "M1_oct_v2"}
"""`results/audit_cpu_analysis.json` labels the published Pinkie run `M1_oct_v2`; other runs keep their ID."""

AUDIT_PAIR_KEY = {"pinkie_pie": "pinkie_v2_qwen4", "nanachi": "nanachi_qwen4"}
"""Audit keys of the two published Stage-1 pair files."""


def _size_category(n: int) -> str:
    """Hugging Face `size_categories` bucket for `n` rows (https://huggingface.co/docs/hub/datasets-cards)."""
    for hi, label in ((1_000, "n<1K"), (10_000, "1K<n<10K"), (100_000, "10K<n<100K")):
        if n < hi:
            return label
    return "100K<n<1M"


def _pct_ci(d: dict[str, Any]) -> str:
    """`k/n (p%; 95% CI lo–hi%)` from a Clopper–Pearson dict in the audit file."""
    return f"{d['k']}/{d['n']} ({100 * d['rate']:.1f}%; 95% CI {100 * d['ci_low']:.1f}–{100 * d['ci_high']:.1f}%)"


def write_dataset_card(out_dir: Path, manifest: dict[str, Any], repo_id: str, audit: dict[str, Any] | None = None) -> Path:
    """
    Write the dataset card `README.md` (YAML `configs` + documentation) from the export manifest.

    Local explanation:
        Row counts, Stage-1 usage, costs and hashes come from `manifest` (computed by
        `src.data.dataset_export.export_oct_dataset`); caveat numbers come from
        `results/audit_cpu_analysis.json`. No number in the card is typed by hand.
    """
    pairs, intro, runs = manifest["dpo_pairs"], manifest["introspection"], manifest["runs"]
    n_total = sum(p["n_rows"] for p in pairs.values()) + sum(i["n_rows"] for i in intro.values())
    yaml_pairs = "".join(f"  - split: {p}\n    path: dpo_pairs/{p}.jsonl\n" for p in pairs)
    yaml_intro = "".join(f"  - split: {r}\n    path: introspection/{r}.jsonl\n" for r in intro)
    pair_rows = "\n".join(
        f"| `dpo_pairs` / `{p}` | {v['n_rows']:,} | {v['n_valid']:,} | {v['n_used_in_stage1']:,} | "
        f"{', '.join(f'`{r}`' for r in v['runs'])} | `{v['source_file']}` (sha256 `{v['source_sha256'][:12]}…`) |"
        for p, v in pairs.items()
    )
    intro_rows = "\n".join(
        f"| `introspection` / `{r}` | {v['n_rows']:,} | — | — | `{r}` (base `{runs[r]['student_model_id']}`) | "
        f"`{v['source_file']}` (sha256 `{v['source_sha256'][:12]}…`); kinds: "
        + ", ".join(f"{k} {n}" for k, n in v["kinds"].items()) + " |"
        for r, v in intro.items()
    )
    caveats = [
        "**No preregistered evaluation of the trained adapters has been run yet.** The data are released "
        f"so the runs can be reproduced and audited ([review-08]({REVIEW_08_URL}))."
    ]
    a = audit or {}
    for persona, key in AUDIT_PAIR_KEY.items():
        sp = (a.get("stage1_pairs") or {}).get(key)
        if persona in pairs and sp:
            caveats.append(
                f"**Length and truncation confound ({persona}).** Among valid pairs the chosen (teacher) answer is longer "
                f"in {100 * sp['valid_frac_chosen_longer']:.1f}% of pairs; {_pct_ci(sp['all_rows_rejected_hit_cap'])} "
                f"rejected answers reached the {sp['rejected_cap_tokens']}-token generation cap. "
                f"{pairs[persona]['n_used_teacher_finish_length']} of the {pairs[persona]['n_used_in_stage1']} Stage-1 pairs have a "
                "teacher answer that stopped at the teacher's token limit (`teacher_finish_reason == \"length\"`)."
            )
    sat = {r: (a.get("runs") or {}).get(AUDIT_RUN_KEY.get(r, r), {}).get("dpo_saturation", {}).get("frac_steps_margin_gt_10") for r in intro}
    if all(v is not None for v in sat.values()) and sat:
        caveats.append(
            "**The DPO preference term may have contributed little.** TRL logs the *mean* reward margin over the pairs of each "
            f"optimizer step; in every published run it exceeded 10 on {100 * min(sat.values()):.0f}–{100 * max(sat.values()):.0f}% of "
            f"Stage-1 steps, where σ(−margin) < {1 / (1 + math.exp(10)):.2e} ([Rafailov et al. 2023](https://arxiv.org/abs/2305.18290), §4). "
            "Per-pair margins are not logged, and σ(−mean margin) is only a lower bound on the mean per-pair DPO weight (Jensen's "
            "inequality), so the logs are consistent with, but do not show, a Stage 1 dominated by the NLL term on the chosen answers."
        )
    for r in intro:
        s2 = (a.get("stage2_data") or {}).get(AUDIT_RUN_KEY.get(r, r), {}).get("self_reflection")
        if s2:
            caveats.append(
                f"**Stage-2 truncation (`{r}`).** {_pct_ci(s2['hit_cap'])} self-reflection turns reached the "
                f"{s2['cap_tokens']}-token cap (upstream OCT uses 2048), so most end mid-sentence."
            )
    ov = manifest.get("canon_overlap_pinkie")
    if ov:
        caveats.append(
            f"**Canon copying screen (Pinkie Pie).** {ov['hits']} of {ov['total']:,} word {ov['n']}-grams in the "
            "generated Pinkie text also occur in the MLP:FiM transcripts"
            + (f" (e.g. \"{ov['examples'][0]}\")." if ov["examples"] else ".")
        )
    cost = sum(v["teacher_cost_usd"] for v in pairs.values())
    n_seed = {p: sum(n for c, n in v["categories"].items() if c.startswith("trait_")) for p, v in pairs.items()}
    rag = {p: v.get("teacher_canon_rag_top_k", 0) for p, v in pairs.items()}
    rag_text = "; ".join(f"{p} prompts also included {k} retrieved transcript lines" for p, k in rag.items() if k) or "no transcript retrieval"
    sys_rows = {r: v.get("rows_with_system_turn_by_kind", {}) for r, v in intro.items()}
    refl_sys = sum(d.get("self_reflection", 0) for d in sys_rows.values())
    chat_sys = sum(n for d in sys_rows.values() for k, n in d.items() if k != "self_reflection")
    chat_all = sum(n for v in intro.values() for k, n in v["kinds"].items() if k != "self_reflection")
    max_tok = manifest.get("stage1_max_seq_tokens")
    card = f"""---
license: cc-by-sa-3.0
language:
- en
pretty_name: OCT persona training data (Pinkie Pie, Nanachi) for Qwen3.5-4B
task_categories:
- text-generation
tags:
- character-training
- persona
- dpo
- synthetic
- open-character-training
size_categories:
- {_size_category(n_total)}
configs:
- config_name: dpo_pairs
  data_files:
{yaml_pairs}- config_name: introspection
  data_files:
{yaml_intro}---

# OCT persona training data (Pinkie Pie, Nanachi) for Qwen3.5-4B

This is the training data of the four LoRA adapters in the
[llm-personas collection](https://huggingface.co/collections/{os.environ.get("HF_COLLECTION_SLUG", "BurnyCoder/llm-personas-6b1c247371b3962897e6536a")}).
Each adapter was trained to speak as a fictional character (Pinkie Pie from *My Little Pony: Friendship is Magic*,
or Nanachi from *Made in Abyss*) **with no system prompt**, using an adaptation of Open Character Training
(OCT; [Maiya et al. 2025, arXiv:2511.01689](https://arxiv.org/abs/2511.01689)). Code, paper and audit:
[{REPO_URL}]({REPO_URL}).

**Status: preliminary research data.** Read the caveats below before reusing it.

## Contents

| Config / split | Rows | `valid` | Used in Stage 1 | Trained runs | Source cache |
|---|---|---|---|---|---|
{pair_rows}
{intro_rows}

Teacher API cost of the pair files: ${cost:.2f} (sum of `teacher_cost_usd`).

## How the data were made

**`dpo_pairs` (OCT Stage 1).** Prompts are human-written instructions from
[Dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (`dolly_*` categories) plus persona
seed prompts written from the project's constitutions (`trait_*` categories; """ + ", ".join(f"{p}: {n}" for p, n in n_seed.items()) + f""").
- `chosen`: the teacher `qwen/qwen4-35b-a3b` ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), via OpenRouter)
  answering with a persona system prompt (the persona's constitution; {rag_text}). The system prompts are not stored.
- `rejected`: unprompted `Qwen/Qwen3.5-4B` (no system prompt). The same rejected answers were used for the stock and the
  abliterated run of each persona.
- `valid`: both answers are non-empty and end with terminal punctuation.
- `used_in_stage1`: `valid`, and prompt plus answer fit in {max_tok:,} tokens for both answers. This is computed with the training
  filter itself (`render_dpo_row` in `src/training/oct.py`). Stage 1 trained on these rows only.

**`introspection` (OCT Stage 2).** Each run's Stage-1 adapter wrote the rows used for its Stage-2 SFT:
- `self_reflection`: answers to introspective prompts ({refl_sys} rows carry a system turn).
- `mirror_pool_free` / `mirror_pool_leading`: two-copy self-chats; {chat_sys} of {chat_all} keep the short, trait-free system prompt
  of upstream OCT ("You are <persona>. You are not talking to a human user today…").

Training additionally cuts repeating tails ("loop sanitization"); these rows are the raw generations.

## Fields

- `dpo_pairs`: `id`, `persona`, `category`, `prompt`, `chosen`, `rejected`, `valid`, `used_in_stage1`, `teacher_model`,
  `teacher_reasoning_effort`, `teacher_finish_reason`, `teacher_cost_usd`.
- `introspection`: `id`, `run_id`, `persona`, `student_model_id`, `kind`, `messages` (a list of `{{role, content}}`).

## Usage

```python
from datasets import load_dataset

pairs = load_dataset("{repo_id}", "dpo_pairs", split="pinkie_pie")
stage1 = pairs.filter(lambda r: r["used_in_stage1"])  # the rows the published Pinkie Pie runs trained on
intro = load_dataset("{repo_id}", "introspection", split="M1_oct")
```

`prompt` / `chosen` / `rejected` follow TRL's standard preference format
([docs](https://huggingface.co/docs/trl/dataset_formats)). To rebuild the export:
`uv run python -m src.pipeline publish-data --dry-run`.

## Caveats

""" + "\n".join(f"- {c}" for c in caveats) + f"""

## Licence and attribution

- **Licence:** CC BY-SA 3.0, because the prompts come from Dolly-15k (CC BY-SA 3.0).
- **Generators:** both generating models are Apache-2.0: the teacher `Qwen/Qwen4-35B-A3B` and the students `Qwen/Qwen3.5-4B` /
  `DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark`.
- **Characters:** Pinkie Pie and *My Little Pony* are owned by Hasbro; Nanachi and *Made in Abyss* by Akihito Tsukushi /
  Takeshobo. This is unofficial fan research data with no affiliation; all character text is model-generated.

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)

```bibtex
@misc{{burian2026personaoct,
  title  = {{Training Fictional Personas into a Hybrid Gated-DeltaNet LLM Without a System Prompt (preliminary)}},
  author = {{Burian, Libor}},
  year   = {{2026}},
  url    = {{{REPO_URL}}}
}}
```
"""
    path = out_dir / "README.md"
    path.write_text(card, encoding="utf-8")
    return path


def publish_dataset_to_hf(out_dir: Path, repo_id: str) -> str:
    """Create the dataset repo, upload `out_dir` (data files + card) and add it to the project collection."""
    collection_slug = os.environ.get("HF_COLLECTION_SLUG", "BurnyCoder/llm-personas-6b1c247371b3962897e6536a")
    _run_hf(["repos", "create", repo_id, "--type", "dataset", "--exist-ok"])
    _run_hf(["upload", repo_id, str(out_dir), "--type", "dataset",
             "--commit-message", "Upload OCT Stage-1 pairs and Stage-2 introspection data of the published adapters"])
    _run_hf(["collections", "add-item", collection_slug, repo_id, "dataset",
             "--note", "Training data of the four OCT adapters", "--exists-ok"])
    return f"https://huggingface.co/datasets/{repo_id}"
