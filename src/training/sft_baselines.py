"""
Supervised fine-tuning (SFT) baselines and trained negative controls:
  - `C1_neutral_sft_control`: QLoRA SFT on unprompted neutral `Qwen3.5-4B` completions.
  - `B3_script_sft`: Naive QLoRA SFT on canonical MLP:FiM `train_episodes` dialogue pairs.
  - `B4_offpolicy_sft_distill`: Off-policy CE context distillation on `enable_thinking=False`
    teacher responses (system prompt stripped; matched teacher compute parity per Review #1).

Grounded in:
    - Context Distillation (Askell et al., 2021): https://arxiv.org/abs/2112.00861
    - Learning by Distilling Context (Snell et al., 2022): https://arxiv.org/abs/2209.15189
    - TRL SFTTrainer: https://huggingface.co/docs/trl/sft_trainer
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import torch
from datasets import Dataset
from trl import SFTConfig, SFTTrainer

from src.data.canon_retriever import CanonPinkieRetriever
from src.data.teacher_cache import generate_oct_dpo_cache, generate_single_teacher_cache
from src.training.callbacks import LiveDashboardTrainerCallback
from src.training.oct import _latest_hf_checkpoint, format_sft_messages_dataset_zero_sys
from src.utils.config import RuntimePaths
from src.utils.logging_utils import RunLogger
from src.utils.model_loader import (
    attach_qwen35_lora,
    get_vram_stats_mb,
    load_qwen35_base,
    release_gpu_memory,
    resolve_trainer_optimizer,
)
from src.utils.seed import seed_everything


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def train_sft_baseline(
    run_cfg: dict[str, Any],
    constitution: dict[str, Any],
    paths: RuntimePaths,
    logger: RunLogger,
    seed: int = 42,
    max_steps_override: int | None = None,
    stylometric_scorer: Callable[[list[str]], float] | None = None,
) -> dict[str, Any]:
    """Train `C1_neutral_sft_control`, `B3_script_sft`, or `B4_offpolicy_sft_distill`."""
    seed_everything(seed)
    t0 = time.time()
    run_id = run_cfg["run_id"]
    method = run_cfg["method"]
    model_id = run_cfg["student_model_id"]

    # 1. Resolve zero-system-prompt SFT records for each baseline/control method.
    if method == "sft_mlp_scripts":
        # Strictly train_episodes pairs (`prev_speaker -> Pinkie Pie`).
        raw_pairs = _read_jsonl(paths.data_dir / "b3_script_sft_train.jsonl")
        sft_records = [
            {
                "messages": [
                    {"role": "user", "content": r["prompt"]},
                    {"role": "assistant", "content": r["response"]},
                ]
            }
            for r in raw_pairs
        ]
    elif method == "sft_neutral_control":
        # Reuses unprompted base `rejected_text` generated on `train_prompts` (zero Pinkie prompt!).
        dpo_cache_path = paths.cache_dir / "oct_dpo_pairs.jsonl"
        train_prompts = _read_jsonl(paths.data_dir / "train_prompts.jsonl")
        if not dpo_cache_path.exists():
            gen_model, gen_tok = load_qwen35_base(model_id=model_id, quantize_4bit=True, for_training=False)
            retriever = CanonPinkieRetriever(
                paths.data_dir / "pinkie_train_canon.jsonl",
                manifest_path=paths.data_dir / "mlp_episode_splits.json",
            )
            generate_oct_dpo_cache(
                gen_model, gen_tok, train_prompts, constitution, retriever, dpo_cache_path, logger
            )
            del gen_model, gen_tok
            release_gpu_memory()
        dpo_rows = _read_jsonl(dpo_cache_path)
        sft_records = [
            {
                "messages": [
                    {"role": "user", "content": r["prompt"]},
                    {"role": "assistant", "content": r["rejected_text"]},
                ]
            }
            for r in dpo_rows
            if r.get("rejected_text", "").strip()
        ]
    elif method == "sft_offpolicy_distill":
        # Pure objective control matching M2_opcd/M3 teacher (`enable_thinking=False`, Review #1 fix).
        cache_path = paths.cache_dir / "teacher_nothink_cache.jsonl"
        train_prompts = _read_jsonl(paths.data_dir / "train_prompts.jsonl")
        if not cache_path.exists() or len(_read_jsonl(cache_path)) < len(train_prompts):
            gen_model, gen_tok = load_qwen35_base(model_id=model_id, quantize_4bit=True, for_training=False)
            retriever = CanonPinkieRetriever(
                paths.data_dir / "pinkie_train_canon.jsonl",
                manifest_path=paths.data_dir / "mlp_episode_splits.json",
            )
            generate_single_teacher_cache(
                model=gen_model,
                tokenizer=gen_tok,
                prompts=train_prompts,
                constitution=constitution,
                retriever=retriever,
                out_path=cache_path,
                logger=logger,
                batch_size=8,
                temperature=0.7,
                role_tag="b4_teacher_nothink",
            )
            del gen_model, gen_tok
            release_gpu_memory()
        sft_records = [r for r in _read_jsonl(cache_path) if r.get("response", "").strip()]
    else:
        raise ValueError(f"Unknown SFT baseline method: {method}")

    # 2. Load 4-bit QLoRA model and train with TRL SFTTrainer (resumable checkpoints every 25 steps).
    base_model, tokenizer = load_qwen35_base(model_id=model_id, quantize_4bit=True, for_training=True)
    lora_cfg = run_cfg["lora"]
    model = attach_qwen35_lora(
        base_model,
        target_modules=lora_cfg["target_modules_full_lang"],
        r=int(run_cfg.get("lora_r", lora_cfg["r"])),
        lora_alpha=int(run_cfg.get("lora_alpha", lora_cfg["lora_alpha"])),
        lora_dropout=float(lora_cfg["lora_dropout"]),
    )

    dataset: Dataset = format_sft_messages_dataset_zero_sys(
        sft_records, tokenizer, max_length=1024, seed=seed
    )
    logger.info(
        f"[{run_id}] SFT dataset size: {len(dataset)} zero-system-prompt assistant-only examples."
    )

    run_dir = paths.checkpoints_dir / f"{run_id}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    eff_bs = int(run_cfg.get("effective_batch_size", 16))

    sft_args = SFTConfig(
        output_dir=str(run_dir),
        dataset_kwargs={"skip_prepare_dataset": True},
        shuffle_dataset=True,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=max(1, eff_bs),
        num_train_epochs=float(run_cfg.get("epochs", 2)),
        max_steps=max_steps_override if max_steps_override is not None else -1,
        learning_rate=float(run_cfg.get("learning_rate", 8e-5)),
        lr_scheduler_type="cosine",
        warmup_steps=0.10,
        max_grad_norm=1.0,
        optim=resolve_trainer_optimizer(),
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True,
        max_length=1024,
        logging_steps=1,
        save_strategy="steps",
        save_steps=int(run_cfg.get("checkpoint_every_steps", 25)),
        save_total_limit=2,
        report_to=[],
        seed=seed,
    )

    callback = LiveDashboardTrainerCallback(
        run_logger=logger,
        tokenizer=tokenizer,
        stage_name=method,
        probe_every_steps=int(run_cfg.get("eval_val_every_steps", 25)),
        stylometric_scorer=stylometric_scorer,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        callbacks=[callback],
    )

    resume_ckpt = _latest_hf_checkpoint(run_dir)
    if resume_ckpt:
        logger.info(f"[{run_id}] Resuming SFT from checkpoint: {resume_ckpt}")
    train_out = trainer.train(resume_from_checkpoint=resume_ckpt)

    final_adapter = run_dir / "final_adapter"
    model.save_pretrained(str(final_adapter))
    tokenizer.save_pretrained(str(final_adapter))

    summary = {
        "run_id": run_id,
        "method": method,
        "seed": seed,
        "train_examples": len(dataset),
        "global_steps": int(train_out.global_step),
        "train_loss": float(train_out.training_loss),
        "gpu_minutes": round((time.time() - t0) / 60.0, 2),
        "vram": get_vram_stats_mb(),
        "final_adapter_path": str(final_adapter),
    }
    (paths.checkpoints_dir / f"{run_id}_seed{seed}_train_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    del trainer, model, base_model, tokenizer
    release_gpu_memory()
    return summary
