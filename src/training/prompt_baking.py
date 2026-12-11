"""
Prompt Baking & Iterative Prompt Pursuit implementation — Main Method #3 (`M3_prompt_baking`).

Global context:
    Faithfully implements Bhargava, Witkowski, Detkov, & Thomson (2024, arXiv:2409.13697):
      - Round 1 (Prompt Baking): Samples higher-temperature (`T=1.5`) off-policy trajectories from
        the frozen prompted teacher, then minimizes shifted merged top-256 **Forward KL**
        `D_KL(pi_teacher(. | c, x) || pi_student(. | x))` via `peft_model.disable_adapter()`
        (fixing the unshifted logit-mask bug in `AlexanderDetkov/Prompt-Baking/train_loop.py#L231`).
      - Round 2 (Prompt Pursuit): Re-prompts the Round-1 baked model WITH the Pinkie Pie
        constitution to generate amplified trajectories, then bakes again into unprompted weights!
      - Saves intermediate epoch checkpoints supporting Half-Baking analysis.

Grounded in:
    - Prompt Baking paper: https://arxiv.org/abs/2409.13697
    - Official codebase: https://github.com/AlexanderDetkov/Prompt-Baking/blob/main/train_loop.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import bitsandbytes as bnb
import torch
from transformers import get_cosine_schedule_with_warmup

from src.data.canon_retriever import CanonPinkieRetriever
from src.data.teacher_cache import generate_single_teacher_cache
from src.training.callbacks import run_live_validation_probe
from src.training.chunked_kl import (
    extract_chunked_topk_logprobs,
    gather_chunked_logprobs_at_indices,
    kl_from_merged_logprobs,
    merge_topk_indices,
    slice_response_predicting_logits,
)
from src.utils.config import RuntimePaths
from src.utils.logging_utils import RunLogger
from src.utils.model_loader import (
    attach_qwen35_lora,
    format_chat_prompt,
    get_vram_stats_mb,
    load_qwen35_base,
    load_qwen35_with_adapter,
    release_gpu_memory,
)
from src.utils.seed import seed_everything


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _run_forward_kl_baking_round(
    model: Any,
    tokenizer: Any,
    trajectories: list[dict[str, Any]],
    out_dir: Path,
    logger: RunLogger,
    round_idx: int,
    epochs: int = 2,
    grad_accum: int = 16,
    lr: float = 1e-4,
    kl_topk: int = 256,
    kl_renorm_topk: bool = True,
    max_steps_override: int | None = None,
    stylometric_scorer: Callable[[list[str]], float] | None = None,
) -> dict[str, Any]:
    """Run one Prompt Baking round minimizing shifted merged top-256 Forward KL on `trajectories`."""
    valid_trajs = [t for t in trajectories if t.get("response", "").strip()]
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_updates = max(1, (len(valid_trajs) * epochs) // grad_accum)
    if max_steps_override is not None:
        total_updates = min(total_updates, max_steps_override)

    optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=lr, betas=(0.9, 0.98), weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(total_updates * 0.1)), num_training_steps=total_updates
    )

    step = 0
    total_tokens = 0
    accum_kls: list[float] = []
    optimizer.zero_grad(set_to_none=True)
    model.train()

    for epoch in range(1, epochs + 1):
        for idx, rec in enumerate(valid_trajs):
            if step >= total_updates:
                break

            resp_text = rec["response"].strip()
            resp_ids = tokenizer.encode(resp_text + tokenizer.eos_token, add_special_tokens=False)
            if len(resp_ids) < 2 or len(resp_ids) > 450:
                continue

            s_prompt = format_chat_prompt(
                tokenizer, rec["prompt"], system_prompt=None, enable_thinking=False, add_generation_prompt=True
            )
            t_prompt = format_chat_prompt(
                tokenizer,
                rec["prompt"],
                system_prompt=rec["system_prompt"],
                enable_thinking=False,
                add_generation_prompt=True,
            )

            s_prompt_ids = tokenizer.encode(s_prompt, add_special_tokens=False)
            t_prompt_ids = tokenizer.encode(t_prompt, add_special_tokens=False)
            resp_t = torch.tensor(resp_ids, dtype=torch.long, device=model.device)
            resp_len = len(resp_ids)
            total_tokens += resp_len

            s_full = torch.cat([torch.tensor(s_prompt_ids, dtype=torch.long, device=model.device), resp_t]).unsqueeze(0)
            t_full = torch.cat([torch.tensor(t_prompt_ids, dtype=torch.long, device=model.device), resp_t]).unsqueeze(0)

            # Compute merged top-256 union and frozen teacher logprobs via `disable_adapter()`.
            with torch.no_grad():
                s_probe = slice_response_predicting_logits(
                    model(input_ids=s_full, use_cache=False).logits, resp_len
                )
                _, s_topk = extract_chunked_topk_logprobs(s_probe, k=kl_topk, chunk_size=64)
                del s_probe

                with model.disable_adapter():
                    t_logits = slice_response_predicting_logits(
                        model(input_ids=t_full, use_cache=False).logits, resp_len
                    )
                    _, t_topk = extract_chunked_topk_logprobs(t_logits, k=kl_topk, chunk_size=64)
                    merged_idx = merge_topk_indices(s_topk, t_topk)
                    t_lp = gather_chunked_logprobs_at_indices(t_logits, merged_idx, chunk_size=64).detach()
                    del t_logits

            # Student forward pass with gradients -> exact Forward KL (`D_KL(teacher || student)`).
            s_logits = slice_response_predicting_logits(
                model(input_ids=s_full, use_cache=False).logits, resp_len
            )
            s_lp = gather_chunked_logprobs_at_indices(s_logits, merged_idx, chunk_size=64)
            token_kl = kl_from_merged_logprobs(
                student_lp=s_lp, teacher_lp=t_lp, direction="forward", renorm_topk=kl_renorm_topk
            )
            loss = token_kl.mean() / grad_accum
            if torch.isfinite(loss):
                loss.backward()
                accum_kls.append(float(token_kl.mean().detach().item()))
            del s_logits, s_lp, t_lp, merged_idx, token_kl

            if (idx + 1) % grad_accum == 0:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                mean_kl = sum(accum_kls) / max(len(accum_kls), 1)
                accum_kls.clear()

                metrics: dict[str, Any] = {
                    "stage": f"prompt_baking_r{round_idx}",
                    "forward_kl": round(mean_kl, 5),
                    "grad_norm": round(grad_norm, 4),
                    "learning_rate": float(scheduler.get_last_lr()[0]),
                    "total_tokens_seen": total_tokens,
                    **get_vram_stats_mb(),
                }
                if step % 25 == 0:
                    metrics.update(
                        run_live_validation_probe(model, tokenizer, logger, step, stylometric_scorer)
                    )
                logger.log_metric(step=step, metrics=metrics)

        # Save half-baked epoch checkpoint cleanly.
        ep_dir = out_dir / f"round{round_idx}_epoch{epoch}"
        model.save_pretrained(str(ep_dir))

    return {"round": round_idx, "steps": step, "total_tokens": total_tokens}


def train_prompt_baking(
    run_cfg: dict[str, Any],
    constitution: dict[str, Any],
    paths: RuntimePaths,
    logger: RunLogger,
    seed: int = 42,
    max_steps_override: int | None = None,
    stylometric_scorer: Callable[[list[str]], float] | None = None,
) -> dict[str, Any]:
    """Train `M3_prompt_baking` with Round-1 Prompt Baking + Round-2 Prompt Pursuit."""
    seed_everything(seed)
    t0 = time.time()
    run_id = run_cfg["run_id"]
    model_id = run_cfg["student_model_id"]
    pursuit_rounds = int(run_cfg.get("pursuit_rounds", 2))
    epochs_per_round = int(run_cfg.get("epochs_per_round", 2))
    sampling_temp = float(run_cfg.get("sampling_temperature", 1.5))

    train_prompts = _read_jsonl(paths.data_dir / "train_prompts.jsonl")
    retriever = CanonPinkieRetriever(
        paths.data_dir / "pinkie_train_canon.jsonl",
        manifest_path=paths.data_dir / "mlp_episode_splits.json",
    )
    run_dir = paths.checkpoints_dir / f"{run_id}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    round_stats: list[dict[str, Any]] = []
    current_adapter: Path | None = None

    for r_idx in range(1, pursuit_rounds + 1):
        traj_path = paths.cache_dir / f"prompt_baking_{run_id}_seed{seed}_r{r_idx}.jsonl"
        if not traj_path.exists() or len(_read_jsonl(traj_path)) < len(train_prompts):
            logger.info(f"[{run_id}] Generating Round-{r_idx} trajectories (T={sampling_temp})...")
            if current_adapter is None:
                gen_model, gen_tok = load_qwen35_base(model_id=model_id, quantize_4bit=True, for_training=False)
            else:
                # Prompt Pursuit: re-prompt the already-baked Round-1 adapter with the constitution!
                gen_model, gen_tok = load_qwen35_with_adapter(
                    str(current_adapter), model_id=model_id, quantize_4bit=True, is_trainable=False
                )
            generate_single_teacher_cache(
                model=gen_model,
                tokenizer=gen_tok,
                prompts=train_prompts,
                constitution=constitution,
                retriever=retriever,
                out_path=traj_path,
                logger=logger,
                batch_size=4,
                temperature=sampling_temp,
                role_tag=f"prompt_baking_r{r_idx}_traj",
            )
            del gen_model, gen_tok
            release_gpu_memory()

        if current_adapter is None:
            base_model, tokenizer = load_qwen35_base(model_id=model_id, quantize_4bit=True, for_training=True)
            lora_cfg = run_cfg["lora"]
            model = attach_qwen35_lora(
                base_model,
                target_modules=lora_cfg["target_modules_full_lang"],
                r=int(run_cfg.get("lora_r", lora_cfg["r"])),
                lora_alpha=int(run_cfg.get("lora_alpha", lora_cfg["lora_alpha"])),
                lora_dropout=float(lora_cfg["lora_dropout"]),
            )
        else:
            model, tokenizer = load_qwen35_with_adapter(
                str(current_adapter), model_id=model_id, quantize_4bit=True, is_trainable=True
            )

        r_stat = _run_forward_kl_baking_round(
            model=model,
            tokenizer=tokenizer,
            trajectories=_read_jsonl(traj_path),
            out_dir=run_dir,
            logger=logger,
            round_idx=r_idx,
            epochs=epochs_per_round,
            grad_accum=int(run_cfg.get("effective_batch_size", 16)),
            lr=float(run_cfg.get("learning_rate", 1e-4)),
            kl_topk=int(run_cfg.get("kl_topk", 256)),
            kl_renorm_topk=bool(run_cfg.get("kl_renorm_topk", True)),
            max_steps_override=max_steps_override,
            stylometric_scorer=stylometric_scorer,
        )
        round_stats.append(r_stat)

        current_adapter = run_dir / f"round{r_idx}_final"
        model.save_pretrained(str(current_adapter))
        tokenizer.save_pretrained(str(current_adapter))
        del model, tokenizer
        release_gpu_memory()

    final_dir = run_dir / "final_adapter"
    if current_adapter is not None:
        import shutil

        if final_dir.exists():
            shutil.rmtree(final_dir)
        shutil.copytree(current_adapter, final_dir)

    summary = {
        "run_id": run_id,
        "method": "prompt_baking",
        "seed": seed,
        "rounds": round_stats,
        "gpu_minutes": round((time.time() - t0) / 60.0, 2),
        "final_adapter_path": str(final_dir),
    }
    (paths.checkpoints_dir / f"{run_id}_seed{seed}_train_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
