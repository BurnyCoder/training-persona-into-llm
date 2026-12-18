"""
Prompt Baking & Iterative Prompt Pursuit implementation — Main Method #3 (`M3_prompt_baking`).

Global context:
    Faithfully implements Bhargava, Witkowski, Detkov, & Thomson (2024, arXiv:2409.13697):
      - Round 1 (Prompt Baking, theta_1 = B(theta_0, u)): Samples higher-temperature (`T=1.5`)
        off-policy trajectories from the frozen prompted base model, then minimizes the shifted
        **Forward KL** `D_KL(pi_theta0(. | u, x) || pi_student(. | x))`, truncated and renormalized
        over the merged top-256 union (biased; upstream OPCD non-default `kl_merge_indice=True,
        kl_renorm_topk=True`), with the base-model teacher via `peft_model.disable_adapter()`
        (fixing the unshifted logit-mask bug in `AlexanderDetkov/Prompt-Baking/train_loop.py#L231`).
      - Round i>=2 (Prompt Pursuit, theta_{i+1} = B(theta_i, u), paper Sec. "Prompt Pursuit"): the
        TEACHER is the previous-round baked model theta_i re-prompted with the constitution u (a frozen
        copy of the round-i adapter, PEFT adapter name `teacher`); the STUDENT starts from theta_i
        (trainable PEFT `default` adapter, kept as `default` so `save_pretrained` writes it to the
        checkpoint root). Trajectories are also sampled from theta_i + u.
      - Saves intermediate epoch checkpoints (`round{i}_epoch{e}`); the paper's half-baking is
        early stopping, i.e. evaluating `round1_epoch1` (`A7b_true_half_baking`).

Grounded in:
    - Prompt Baking paper: https://arxiv.org/abs/2409.13697
    - Official codebase: https://github.com/AlexanderDetkov/Prompt-Baking/blob/main/train_loop.py
"""

from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path
from typing import Any, Callable

import torch
from transformers import get_cosine_schedule_with_warmup

from src.data.canon_retriever import CanonPinkieRetriever
from src.data.teacher_cache import generate_single_teacher_cache
from src.training.callbacks import run_live_validation_probe
from src.training.chunked_kl import teacher_student_merged_topk_kl
from src.utils.config import RuntimePaths
from src.utils.logging_utils import RunLogger
from src.utils.model_loader import (
    attach_qwen35_lora,
    build_lora_optimizer,
    format_chat_prompt,
    get_vram_stats_mb,
    load_qwen35_base,
    load_qwen35_with_adapter,
    release_gpu_memory,
)
from src.utils.seed import seed_everything


# PEFT adapter names: the trainable student keeps PEFT's `default` name (checkpoint-root layout);
# the frozen Prompt-Pursuit teacher theta_i is loaded a second time under this name.
STUDENT_ADAPTER = "default"
TEACHER_ADAPTER = "teacher"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def teacher_context_factory(model: Any, teacher_adapter: str | None) -> Callable[[], Any]:
    """
    Return a zero-argument context-manager factory that makes `model` act as the frozen teacher.

    Local explanation:
        - `teacher_adapter is None` (Round 1): teacher = base theta_0 -> `model.disable_adapter`.
        - otherwise (Prompt Pursuit round >= 2): activate the frozen previous-round adapter with
          `set_adapter(teacher, inference_mode=True)` (PEFT 0.22 keeps an adapter activated with
          `inference_mode=True` at `requires_grad=False` and in eval mode, so no dropout), then restore
          the student adapter, which PEFT re-marks trainable. Callers run the teacher pass under
          `torch.no_grad()`. Note `load_adapter(..., is_trainable=False)` calls `model.eval()`, so the
          round loop re-enters `model.train()`. Grounded in PEFT `peft_model.py`
          (`PeftModel.load_adapter`, `PeftModel.set_adapter`) and
          https://huggingface.co/docs/peft/developer_guides/lora#load-adapters.
    """
    if teacher_adapter is None:
        return model.disable_adapter

    @contextlib.contextmanager
    def _activate_teacher() -> Any:
        student = model.active_adapter
        model.set_adapter(teacher_adapter, inference_mode=True)
        try:
            yield
        finally:
            model.set_adapter(student)

    return _activate_teacher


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
    teacher_adapter: str | None = None,
) -> dict[str, Any]:
    """
    Run one Prompt Baking round minimizing the shifted truncated merged top-K Forward KL on `trajectories`.

    `teacher_adapter=None` uses the base model as teacher (Round 1); a PEFT adapter name uses that
    frozen adapter (Prompt Pursuit). Only parameters of the active student adapter are optimized.
    """
    valid_trajs = [t for t in trajectories if t.get("response", "").strip()]
    teacher_ctx = teacher_context_factory(model, teacher_adapter)
    trainable_params = [
        p for n, p in model.named_parameters() if p.requires_grad and f".{TEACHER_ADAPTER}." not in n
    ]
    total_updates = max(1, (len(valid_trajs) * epochs) // grad_accum)
    if max_steps_override is not None:
        total_updates = min(total_updates, max_steps_override)

    optimizer = build_lora_optimizer(trainable_params, lr=lr, betas=(0.9, 0.98), weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(total_updates * 0.1)), num_training_steps=total_updates
    )

    step = 0
    total_tokens = 0
    accum_kls: list[float] = []
    accum_cov: list[dict[str, float]] = []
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

            # Student probe -> frozen teacher (theta_0 or theta_i adapter) -> student grad pass.
            token_kl, coverage = teacher_student_merged_topk_kl(
                model,
                student_ids=s_full,
                teacher_ids=t_full,
                response_length=resp_len,
                teacher_context=teacher_ctx,
                topk=kl_topk,
                direction="forward",
                renorm_topk=kl_renorm_topk,
            )
            accum_cov.append(coverage)
            loss = token_kl.mean() / grad_accum
            if torch.isfinite(loss):
                loss.backward()
                accum_kls.append(float(token_kl.mean().detach().item()))
            del token_kl

            if (idx + 1) % grad_accum == 0:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                mean_kl = sum(accum_kls) / max(len(accum_kls), 1)
                mean_cov = {
                    k: round(sum(c[k] for c in accum_cov) / max(len(accum_cov), 1), 5)
                    for k in ("student_mass_on_merged_topk", "teacher_mass_on_merged_topk")
                }
                accum_kls.clear()
                accum_cov.clear()

                metrics: dict[str, Any] = {
                    "stage": f"prompt_baking_r{round_idx}",
                    "forward_kl": round(mean_kl, 5),
                    **mean_cov,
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
        model.save_pretrained(str(ep_dir), selected_adapters=[STUDENT_ADAPTER])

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
                batch_size=8,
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
            # Prompt Pursuit: student starts from theta_i (trainable `default`), teacher = frozen theta_i copy.
            model, tokenizer = load_qwen35_with_adapter(
                str(current_adapter), model_id=model_id, quantize_4bit=True, is_trainable=True
            )
            model.load_adapter(str(current_adapter), adapter_name=TEACHER_ADAPTER, is_trainable=False)
            model.set_adapter(STUDENT_ADAPTER)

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
            teacher_adapter=None if current_adapter is None else TEACHER_ADAPTER,
        )
        round_stats.append(r_stat)

        current_adapter = run_dir / f"round{r_idx}_final"
        model.save_pretrained(str(current_adapter), selected_adapters=[STUDENT_ADAPTER])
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
