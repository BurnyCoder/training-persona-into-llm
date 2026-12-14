"""
Hugging Face Hub model-adapter publisher and collection manager.

Global context:
    After every trained model completes, uploads its LoRA adapter directory plus an
    auto-generated, factually grounded Hugging Face Model Card (`README.md`) to
    `BurnyCoder/pinkie-pie-qwen35-4b-<run_id>` and adds it to the single research collection
    `BurnyCoder/pinkie-pie-persona-llm-6b1c247371b3962897e6536a` via the official `hf` CLI.

Grounded in:
    - Hugging Face Hub CLI (`hf repos create`, `hf upload`, `hf collections add-item`)
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any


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
) -> Path:
    """Generate a factually grounded Hugging Face model card from exact config & eval JSON."""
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
**Code & Paper:** [github.com/BurnyCoder/training-persona-into-llm](https://github.com/BurnyCoder/training-persona-into-llm)  
**Collection:** [Persona LLM Research Collection](https://huggingface.co/collections/BurnyCoder/pinkie-pie-persona-llm-6b1c247371b3962897e6536a)

## Overview
- **Character:** {char_name}
- **Run ID:** `{run_id}` (seed `{seed}`)
- **Method:** {run_cfg.get('description', run_cfg.get('method', ''))}
- **Inference Mode:** **ZERO System Prompt** (`enable_thinking=False`)

## Evaluation Results (Auto-Generated from `results/*.json`)
{metrics_block}

## Quick Usage (Zero System Prompt!)
```python
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
import torch

base_id = "{run_cfg.get('student_model_id', 'Qwen/Qwen3.5-4B')}"
adapter_id = "{repo_id}"

tokenizer = AutoTokenizer.from_pretrained(base_id)
model = AutoModelForImageTextToText.from_pretrained(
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
) -> str:
    """Create/update HF repo, upload adapter + model card, and link into project collection."""
    collection_slug = os.environ.get(
        "HF_COLLECTION_SLUG", "BurnyCoder/pinkie-pie-persona-llm-6b1c247371b3962897e6536a"
    )
    repo_id = build_hf_repo_id(run_id, seed, constitution=constitution)

    write_hf_model_card(adapter_dir, run_id, seed, run_cfg, eval_summary, constitution=constitution)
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
