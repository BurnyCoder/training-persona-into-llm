"""
On-Policy Context Distillation (OPCD) training loop — Method #2 (`M2_opcd`), plus ablations
`A1_opcd_forward_kl`, `A2_opcd_no_canon_rag`, `A6_opcd_no_deltanet_lora`, and `S2` sweeps.

Global context:
    Faithfully implements Ye, Dong, Wu, Huang, & Wei (2026, Microsoft Research, arXiv:2602.12275)
    on a single 8 GB GPU via PEFT shared-base `disable_adapter()` toggling and merged top-256
    renormalized analytical KL divergence:
      1. Student (LoRA enabled, ZERO system prompt, `enable_thinking=False`) generates on-policy
         rollout `y ~ pi_theta(. | x)` at `temperature=1.0`.
      2. Frozen teacher (`with model.disable_adapter(), torch.no_grad():`) runs forward pass on
         `[system=Pinkie constitution (+ top-3 canon RAG unless A2), user=x, assistant=y]` and
         extracts teacher top-256 indices & logprobs at shifted positions `[-R-1 : -1]`.
      3. Student (adapter re-enabled, ZERO system prompt) runs forward pass on `[user=x, assistant=y]`
         at shifted positions `[-R-1 : -1]`, computes merged top-256 renormalized Reverse KL
         (or Forward KL for `A1_opcd_forward_kl`), accumulates gradients across `grad_accum_steps=8`
         rollouts, and updates QLoRA parameters with 8-bit paged AdamW + cosine schedule.
      4. Saves full resumable state (LoRA weights + optimizer + scheduler + step counter) every
         25 optimizer steps to `D:\\AI\\...\\checkpoints\\<run_id>_seed<seed>\\`.

Grounded in:
    - Microsoft OPCD official repo: https://github.com/microsoft/LMOps/tree/main/opcd
      (`dp_actor.py#L292-375, L715-745`, `core_algos.py#L854-875`, `scripts/sys_consolidate.sh`)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import bitsandbytes as bnb
import torch
from transformers import get_cosine_schedule_with_warmup

from src.data.canon_retriever import CanonPinkieRetriever
from src.training.callbacks import run_live_validation_probe
from src.training.chunked_kl import (
    extract_chunked_topk_logprobs,
    gather_chunked_logprobs_at_indices,
    kl_from_merged_logprobs,
    merge_topk_indices,
    slice_response_predicting_logits,
)
from src.utils.config import RuntimePaths, render_teacher_system_prompt
from src.utils.logging_utils import RunLogger
from src.utils.model_loader import (
    attach_qwen35_lora,
    format_chat_prompt,
    get_vram_stats_mb,
    load_qwen35_base,
    release_gpu_memory,
)
from src.utils.seed import seed_everything


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _save_resumable_state(
    ckpt_dir: Path,
    model: Any,
    tokenizer: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    step: int,
    total_tokens_seen: int,
) -> None:
    """Persist LoRA weights + optimizer/scheduler/step state for crash-safe resumption."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir / "adapter"))
    tokenizer.save_pretrained(str(ckpt_dir / "adapter"))
    torch.save(
        {
            "step": step,
            "total_tokens_seen": total_tokens_seen,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        },
        ckpt_dir / "trainer_state.pt",
    )


def _find_latest_resumable_step(run_dir: Path) -> Path | None:
    if not run_dir.exists():
        return None
    dirs = [
        p for p in run_dir.iterdir()
        if p.is_dir() and p.name.startswith("step_") and (p / "trainer_state.pt").exists()
    ]
    if not dirs:
        return None
    return max(dirs, key=lambda p: int(p.name.split("_")[-1]))


def train_opcd(
    run_cfg: dict[str, Any],
    constitution: dict[str, Any],
    paths: RuntimePaths,
    logger: RunLogger,
    seed: int = 42,
    max_steps_override: int | None = None,
    stylometric_scorer: Callable[[list[str]], float] | None = None,
) -> dict[str, Any]:
    """
    Train `Qwen/Qwen3.5-4B` with On-Policy Context Distillation (`M2_opcd`, `A1`, `A2`, `A6`, `S2`).

    Local explanation:
        Performs `total_optimizer_steps` updates (default 150 steps x 8 rollouts = 1,200 rollouts).
        Each rollout computes exact shifted teacher top-256 logprobs under `disable_adapter()`,
        merges with student top-256 indices, computes renormalized Reverse KL (or Forward KL for A1),
        and immediately frees intermediate tensors to keep peak VRAM safely under 7 GB on RTX 5070.
    """
    seed_everything(seed)
    t0 = time.time()

    run_id = run_cfg["run_id"]
    model_id = run_cfg["student_model_id"]
    kl_direction = str(run_cfg.get("kl_direction", "reverse"))
    kl_topk = int(run_cfg.get("kl_topk", 256))
    kl_renorm_topk = bool(run_cfg.get("kl_renorm_topk", True))
    use_canon_rag = bool(run_cfg.get("use_canon_rag", True))
    rollout_temp = float(run_cfg.get("rollout_temperature", 1.0))
    max_new_tokens = int(run_cfg.get("max_new_tokens", 256))
    grad_accum = int(run_cfg.get("grad_accum_steps", 8))
    total_steps = (
        int(max_steps_override)
        if max_steps_override is not None
        else int(run_cfg.get("total_optimizer_steps", 150))
    )
    lr = float(run_cfg.get("learning_rate", 8e-5))
    warmup_ratio = float(run_cfg.get("warmup_ratio", 0.10))
    max_grad_norm = float(run_cfg.get("max_grad_norm", 1.0))
    betas = tuple(float(b) for b in run_cfg.get("adam_betas", [0.9, 0.98]))
    ckpt_every = int(run_cfg.get("checkpoint_every_steps", 25))
    val_every = int(run_cfg.get("eval_val_every_steps", 25))

    train_prompts = _read_jsonl(paths.data_dir / "train_prompts.jsonl")
    retriever = (
        CanonPinkieRetriever(
            paths.data_dir / "pinkie_train_canon.jsonl",
            manifest_path=paths.data_dir / "mlp_episode_splits.json",
        )
        if use_canon_rag
        else None
    )

    # Load base model & attach QLoRA adapters (excluding `visual`).
    base_model, tokenizer = load_qwen35_base(model_id=model_id, quantize_4bit=True, for_training=True)
    lora_cfg = run_cfg["lora"]
    preset = run_cfg.get("target_modules_preset", "full_lang")
    target_modules = (
        lora_cfg["target_modules_full_lang"]
        if preset == "full_lang"
        else lora_cfg["target_modules_no_deltanet"]
    )
    model = attach_qwen35_lora(
        base_model,
        target_modules=target_modules,
        r=int(run_cfg.get("lora_r", lora_cfg["r"])),
        lora_alpha=int(run_cfg.get("lora_alpha", lora_cfg["lora_alpha"])),
        lora_dropout=float(lora_cfg["lora_dropout"]),
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=lr, betas=betas, weight_decay=0.01)
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    run_dir = paths.checkpoints_dir / f"{run_id}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Crash-safe resume if an earlier step checkpoint exists.
    start_step = 0
    total_tokens_seen = 0
    latest_ckpt = _find_latest_resumable_step(run_dir)
    if latest_ckpt is not None:
        logger.info(f"[{run_id}] Resuming OPCD from {latest_ckpt}")
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        adapter_file = latest_ckpt / "adapter" / "adapter_model.safetensors"
        if adapter_file.exists():
            set_peft_model_state_dict(model, load_file(str(adapter_file)))
        state = torch.load(latest_ckpt / "trainer_state.pt", map_location="cpu", weights_only=False)
        start_step = int(state["step"])
        total_tokens_seen = int(state["total_tokens_seen"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])

    logger.info(
        f"[{run_id}] Starting OPCD (direction={kl_direction}, topk={kl_topk}, renorm={kl_renorm_topk}, "
        f"canon_rag={use_canon_rag}, preset={preset}, steps={start_step}->{total_steps}, grad_accum={grad_accum})."
    )

    loss_history: list[float] = []
    for step in range(start_step + 1, total_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_kls: list[float] = []
        step_resp_lens: list[int] = []

        for micro_idx in range(grad_accum):
            prompt_idx = ((step - 1) * grad_accum + micro_idx) % len(train_prompts)
            item = train_prompts[prompt_idx]
            user_prompt = item["prompt"]

            # --- 1. On-Policy Rollout from Student (ZERO system prompt, adapter ENABLED) ---
            student_prompt_str = format_chat_prompt(
                tokenizer,
                user_prompt,
                system_prompt=None,
                enable_thinking=False,
                add_generation_prompt=True,
            )
            s_prompt_ids = tokenizer.encode(student_prompt_str, add_special_tokens=False)
            s_prompt_tensor = torch.tensor([s_prompt_ids], dtype=torch.long, device=model.device)

            model.eval()
            if hasattr(model, "config"):
                model.config.use_cache = True
                if hasattr(model.config, "text_config"):
                    model.config.text_config.use_cache = True

            with torch.inference_mode():
                gen_out = model.generate(
                    input_ids=s_prompt_tensor,
                    attention_mask=torch.ones_like(s_prompt_tensor),
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=rollout_temp,
                    top_p=0.95,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            response_ids = gen_out[0, len(s_prompt_ids) :].detach().clone()
            if response_ids.numel() < 2:
                continue
            resp_len = int(response_ids.numel())
            step_resp_lens.append(resp_len)
            total_tokens_seen += resp_len

            # Log untruncated on-policy rollout for full forensic auditability.
            if micro_idx == 0:
                resp_text = tokenizer.decode(response_ids, skip_special_tokens=True).strip()
                logger.log_llm_io(
                    role="opcd_student_rollout",
                    prompt=student_prompt_str,
                    output=resp_text,
                    metadata={"step": step, "prompt_id": item["id"], "resp_tokens": resp_len},
                )

            # Switch back to training mode with KV cache disabled for gradient checkpointing.
            if hasattr(model, "config"):
                model.config.use_cache = False
                if hasattr(model.config, "text_config"):
                    model.config.text_config.use_cache = False
            model.train()

            # Build exact student `[user, response]` and teacher `[system+canon, user, response]` IDs.
            canon_lines = retriever.retrieve(user_prompt, top_k=3) if retriever else None
            teacher_sys = render_teacher_system_prompt(constitution, canon_lines=canon_lines)
            teacher_prompt_str = format_chat_prompt(
                tokenizer,
                user_prompt,
                system_prompt=teacher_sys,
                enable_thinking=False,
                add_generation_prompt=True,
            )
            t_prompt_ids = tokenizer.encode(teacher_prompt_str, add_special_tokens=False)

            student_full_ids = torch.cat(
                [torch.tensor(s_prompt_ids, dtype=torch.long, device=model.device), response_ids]
            ).unsqueeze(0)
            teacher_full_ids = torch.cat(
                [torch.tensor(t_prompt_ids, dtype=torch.long, device=model.device), response_ids]
            ).unsqueeze(0)

            # --- 2. Single-Pass Minimal-VRAM Merged Top-K Union (Student probe -> 1 Teacher pass) ---
            # Ordering student no-grad probe BEFORE the frozen teacher pass avoids a redundant second
            # teacher forward pass (33% faster per step, identical math, peak logit VRAM < 64 MiB).
            with torch.no_grad():
                s_probe_out = model(input_ids=student_full_ids, use_cache=False)
                s_probe_logits = slice_response_predicting_logits(s_probe_out.logits, resp_len)
                _, student_topk_idx = extract_chunked_topk_logprobs(
                    s_probe_logits, k=kl_topk, chunk_size=64
                )
                del s_probe_out, s_probe_logits

                with model.disable_adapter():
                    t_out = model(input_ids=teacher_full_ids, use_cache=False)
                    t_resp_logits = slice_response_predicting_logits(t_out.logits, resp_len)
                    _, teacher_topk_idx = extract_chunked_topk_logprobs(
                        t_resp_logits, k=kl_topk, chunk_size=64
                    )
                    merged_indices = merge_topk_indices(student_topk_idx, teacher_topk_idx)
                    teacher_lp_merged = gather_chunked_logprobs_at_indices(
                        t_resp_logits, merged_indices, chunk_size=64
                    ).detach()
                    del t_out, t_resp_logits

            # Pass B (with grad): student forward pass -> gather at `merged_indices` -> KL backward!
            s_out = model(input_ids=student_full_ids, use_cache=False)
            s_resp_logits = slice_response_predicting_logits(s_out.logits, resp_len)
            student_lp_merged = gather_chunked_logprobs_at_indices(
                s_resp_logits, merged_indices, chunk_size=64
            )

            token_kl = kl_from_merged_logprobs(
                student_lp=student_lp_merged,
                teacher_lp=teacher_lp_merged,
                direction=kl_direction,
                renorm_topk=kl_renorm_topk,
            )
            micro_loss = token_kl.mean() / grad_accum

            if torch.isfinite(micro_loss):
                micro_loss.backward()
                step_kls.append(float(token_kl.mean().detach().item()))
            else:
                logger.warning(f"[{run_id}] Non-finite KL at step={step} micro={micro_idx}; skipping.")

            del s_out, s_resp_logits, student_lp_merged, teacher_lp_merged, merged_indices, token_kl

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm).item())
        optimizer.step()
        scheduler.step()

        mean_kl = sum(step_kls) / max(len(step_kls), 1)
        loss_history.append(mean_kl)

        metrics: dict[str, Any] = {
            "stage": f"opcd_{kl_direction}_kl",
            "kl_loss": round(mean_kl, 5),
            "grad_norm": round(grad_norm, 4),
            "learning_rate": float(scheduler.get_last_lr()[0]),
            "mean_resp_tokens": round(sum(step_resp_lens) / max(len(step_resp_lens), 1), 1),
            "total_tokens_seen": total_tokens_seen,
            **get_vram_stats_mb(),
        }

        if val_every > 0 and step % val_every == 0:
            probe_metrics = run_live_validation_probe(
                model=model,
                tokenizer=tokenizer,
                logger=logger,
                step=step,
                stylometric_scorer=stylometric_scorer,
            )
            metrics.update(probe_metrics)

        logger.log_metric(step=step, metrics=metrics)

        if ckpt_every > 0 and step % ckpt_every == 0:
            _save_resumable_state(
                run_dir / f"step_{step:04d}",
                model,
                tokenizer,
                optimizer,
                scheduler,
                step,
                total_tokens_seen,
            )
            logger.info(f"[{run_id}] Saved resumable checkpoint at step {step}.")

    final_adapter_dir = run_dir / "final_adapter"
    model.save_pretrained(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))

    summary = {
        "run_id": run_id,
        "method": "opcd",
        "kl_direction": kl_direction,
        "use_canon_rag": use_canon_rag,
        "target_modules_preset": preset,
        "seed": seed,
        "global_steps": total_steps,
        "total_tokens_seen": total_tokens_seen,
        "final_kl_loss": round(loss_history[-1], 5) if loss_history else math.nan,
        "gpu_minutes": round((time.time() - t0) / 60.0, 2),
        "vram": get_vram_stats_mb(),
        "final_adapter_path": str(final_adapter_dir),
    }
    (paths.checkpoints_dir / f"{run_id}_seed{seed}_train_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    del model, base_model, optimizer, scheduler, tokenizer
    release_gpu_memory()
    return summary
