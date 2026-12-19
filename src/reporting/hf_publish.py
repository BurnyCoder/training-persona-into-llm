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
    notes = [
        "**No preregistered evaluation has been run yet** (no judge scores, capability benchmarks or "
        "matched-baseline comparisons). Evidence so far: training telemetry, 3 fixed live-probe prompts at "
        f"6 checkpoints, chat-log spot checks and a CPU-only re-analysis ([review-08]({REVIEW_08_URL}))."
    ]
    if not audit:
        return notes
    key = "M1_oct_v2" if run_id == "M1_oct" else run_id
    chat = (audit.get("chat_identity_audit", {}).get("by_model_zero_system_prompt", {}) or {}).get(f"{run_id}_seed{seed}")
    if chat and chat.get("identity_turns"):
        notes.append(
            "**Self-identity:** zero-system-prompt identity questions in the retained chat logs: "
            f"{_ci(chat['identity_break_rate'])} replies broke identity (e.g. naming the base model as itself). "
            "The persona *voice* was learned, but self-identity was not reliably trained."
        )
    else:
        notes.append(
            "**Self-identity is untested:** the live probes contain no identity question and no identity question "
            "to this adapter was retained in the chat logs."
        )
    sat = (audit.get("runs", {}).get(key) or {}).get("dpo_saturation")
    if sat:
        notes.append(
            f"**Stage 1 acted mostly as SFT on the teacher's answers:** the logged DPO reward margin first exceeds 10 "
            f"at step {sat['first_step_margin_gt_10']} and exceeds it at {100 * sat['frac_steps_margin_gt_10']:.1f}% of "
            f"{sat['n_steps']} steps; there the DPO gradient weight σ(−margin) is below {1 / (1 + math.exp(10)):.1e} "
            "(Rafailov et al. 2023, §4), so the update comes mostly from the 0.5×NLL term on the teacher's answer."
        )
    refl = ((audit.get("stage2_data", {}).get(key) or {}).get("self_reflection") or {}).get("hit_cap")
    if refl:
        notes.append(
            f"**Stage-2 data were truncated:** {_ci(refl)} self-reflections hit the 512-token generation cap "
            "(upstream OCT: 2048), so Stage-2 SFT partly trains on text cut off mid-sentence."
        )
    for pair_key, sibling in (("M1_oct_v2_vs_abliterated", "M1_oct"), ("M1_oct_nanachi_vs_abliterated", "M1_oct_nanachi")):
        bo = audit.get("batch_order", {}).get(pair_key)
        if bo and run_id in (sibling, f"{sibling}_abliterated"):
            same = bo["n_steps_num_tokens_differ"] == 0
            notes.append(
                f"**Stock vs. abliterated comparison:** same Stage-1 pairs as the sibling run; per-step token counts "
                f"differ at {bo['n_steps_num_tokens_differ']}/{bo['n_common_steps']} steps, so the batch order was "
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
- Stage-1 prompts: human-written instructions from [`databricks/databricks-dolly-15k`](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (CC BY-SA 3.0) plus persona seed prompts; chosen answers from `{run_cfg.get("teacher_openrouter_model", "the system-prompted base")}` ({run_cfg.get("teacher_backend", "local")} teacher) with the persona constitution{rag_note}; rejected answers from the unprompted base.
- Stage 2: self-reflection and self-interaction transcripts generated by the Stage-1 model.
- The character belongs to its rights holder; this is a non-commercial research adapter.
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
