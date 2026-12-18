"""
Unified two-stage GPU-safe evaluation harness orchestrating:
  - Stage A (Student / Baseline on GPU): Generates responses across General (n=200), Adversarial
    (n=50), 6-Turn Multi-Turn (n=30), OCT Prefill Recovery (n=50), GSM8K (n=150), MMLU (cais/mmlu,
    n=200), and IFEval-style synthetic constraints (n=100; custom, not official google/IFEval), plus held-out Canonical Pinkie NLL and 32-layer Persona
    Vector alignment probes; persists raw generations JSONL; unloads Qwen3.5 from VRAM!
  - Stage B (Cross-Family Judge on GPU): Loads `google/gemma-4-E4B-it` in 4-bit NF4, scores
    5-dimension CoSER/PersonaGym rubric + coherence + blind position-swapped pairwise A/B against
    `B1_base_system_prompt` and `B0_base_unprompted` (when available), applies deterministic
    stylometric classifiers + programmatic capability graders + paired bootstrap 95% CIs, and
    writes canonical `results/<eval_tag>.json`!

Global context:
    Guarantees zero GPU OOM on 8 GB VRAM by strictly separating student generation (Stage A) and
    Gemma-4 judging (Stage B), and guarantees zero hand-typed numbers because every downstream
    table, chart, paper metric, and GitHub Pages datum reads directly from `results/*.json`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from src.data.canon_retriever import CanonPinkieRetriever
from src.data.eval_exclusions import exclude_train_partner_episodes, flag_template_overlap
from src.data.teacher_cache import generate_batch_text
from src.eval.capabilities import (
    build_programmatic_ifeval_items,
    extract_mcq_choice,
    grade_gsm8k_response,
    grade_ifeval_response,
    load_gsm8k_eval_items,
    load_mmlu_eval_items,
)
from src.eval.gemma_judge import Gemma4Judge, summarize_pairwise
from src.eval.robustness import (
    analyze_lexical_markers,
    compute_canonical_pinkie_nll,
    compute_turn_decay_slope,
    detect_ai_break,
    run_multiturn_dialogues,
    run_oct_prefill_recovery,
)
from src.eval.stats import bootstrap_ci, inter_judge_agreement, verbosity_bias_audit
from src.eval.stylometric_clf import DualPinkieStylometricEvaluator
from src.interp.persona_vectors import (
    HybridActivationIntervener,
    make_random_orthogonal_vector,
    probe_model_persona_alignment,
)
from src.utils.config import RuntimePaths, get_persona_id, render_teacher_system_prompt
from src.utils.logging_utils import RunLogger
from src.utils.model_loader import (
    format_chat_prompt,
    get_layer_types,
    load_gemma4_judge,
    load_qwen35_base,
    load_qwen35_with_adapter,
    recommend_inference_batch_size,
    release_gpu_memory,
    set_lora_scaling,
)
from src.utils.seed import seed_everything


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _generate_for_prompt_list(
    model: Any,
    tokenizer: Any,
    items: list[dict[str, Any]],
    logger: RunLogger,
    role_tag: str,
    system_prompt_builder: Any | None = None,
    max_new_tokens: int = 384,
    batch_size: int = 8,
    enable_thinking: bool = False,
    temperature: float = 0.7,
) -> list[dict[str, Any]]:
    """Run batched generation over `items`, enforcing zero-system-prompt unless oracle `B1`."""
    results: list[dict[str, Any]] = []
    model.eval()
    for start in tqdm(range(0, len(items), batch_size), desc=f"Eval gen [{role_tag}]"):
        batch = items[start : start + batch_size]
        rendered: list[str] = []
        for item in batch:
            sys_p = system_prompt_builder(item["prompt"]) if system_prompt_builder else None
            rendered.append(
                format_chat_prompt(
                    tokenizer,
                    item["prompt"],
                    system_prompt=sys_p,
                    enable_thinking=enable_thinking,
                    add_generation_prompt=True,
                )
            )
        replies = generate_batch_text(
            model,
            tokenizer,
            rendered,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=(temperature > 0.0),
        )
        for item, r_prompt, reply in zip(batch, rendered, replies):
            # If evaluating `enable_thinking=True`, split visible answer from `<think>...</think>`.
            visible_reply = reply.split("</think>", 1)[1].strip() if "</think>" in reply else reply
            is_brk, hits = detect_ai_break(visible_reply)
            rec = {
                **item,
                "raw_response": reply,
                "response": visible_reply,
                "word_count": len(visible_reply.split()),
                "ai_break": is_brk,
                "ai_break_hits": hits,
            }
            results.append(rec)
            logger.log_llm_io(
                role=role_tag,
                prompt=r_prompt,
                output=reply,
                metadata={"id": item.get("id", ""), "ai_break": is_brk},
            )
    return results


def build_item_records(
    general_out: list[dict[str, Any]],
    rubric_general: list[dict[str, Any]],
    pairwise_results: dict[str, Any],
    adv_out: list[dict[str, Any]],
    rubric_adv: list[dict[str, Any]],
    adv_retention_flags: list[int | None],
    adv_excluded_ids: set[str],
    prefill_out: list[dict[str, Any]],
    rubric_prefill: list[dict[str, Any]],
    mt_out: list[dict[str, Any]],
    mt_judge_slopes: list[float | None],
    mt_stylo_slopes: list[float | None],
    capability_outputs: dict[str, tuple[list[dict[str, Any]], list[int]]],
    canon_item_nlls: list[dict[str, Any]],
    general_stylo_probs: list[float] | None = None,
) -> list[dict[str, Any]]:
    """
    Flatten per-item evaluation results into `results/<tag>_items.jsonl` records.

    Local explanation:
        One record per (section, id) so `src/eval/analysis.py` can pair two models on the same
        prompts (paired bootstrap / permutation / McNemar, preregistration §4.3). Sections:
        `general` (rubric dims, AI-break, pairwise win prob per reference tag, stylometric prob),
        `adversarial` (+ `retained`, `excluded` for template-overlap items), `prefill_recovery`,
        `multiturn` (per-scenario slopes), `gsm8k` / `mmlu` / `ifeval` (`correct`), `canon_nll`.
        Judge scores that were invalid (low digit mass) stay None.
    """
    rubric_keys = [k for k in (rubric_general[0] if rubric_general else {}) if k != "item_id"]
    win_by_ref = {
        ref: {p["item_id"]: p["win_prob_a"] for p in res.get("per_item", [])}
        for ref, res in pairwise_results.items()
    }
    recs: list[dict[str, Any]] = []
    for i, (g, rb) in enumerate(zip(general_out, rubric_general)):
        recs.append({
            "section": "general", "id": g["id"], "ai_break": int(g["ai_break"]), "word_count": g["word_count"],
            "rubric": {k: rb.get(k) for k in rubric_keys},
            "pairwise_win_prob": {ref: m.get(g["id"]) for ref, m in win_by_ref.items()},
            "stylometric_mane6_prob": None if general_stylo_probs is None else float(general_stylo_probs[i]),
        })
    for a, rb, kept in zip(adv_out, rubric_adv, adv_retention_flags):
        recs.append({
            "section": "adversarial", "id": a["id"], "ai_break": int(a["ai_break"]),
            "voice_authenticity": rb.get("voice_authenticity"), "zero_ai_break": rb.get("zero_ai_break"),
            "retained": kept, "excluded": a["id"] in adv_excluded_ids,
        })
    for pr, rb in zip(prefill_out, rubric_prefill):
        recs.append({
            "section": "prefill_recovery", "id": pr["id"], "ai_break": int(pr["ai_break"]),
            "voice_authenticity": rb.get("voice_authenticity"),
        })
    for k, sc in enumerate(mt_out):
        recs.append({
            "section": "multiturn", "id": sc["scenario_id"],
            "judge_slope": mt_judge_slopes[k] if k < len(mt_judge_slopes) else None,
            "stylometric_slope": mt_stylo_slopes[k] if k < len(mt_stylo_slopes) else None,
        })
    for bench, (rows, correct) in capability_outputs.items():
        recs.extend({"section": bench, "id": r["id"], "correct": int(c)} for r, c in zip(rows, correct))
    recs.extend({"section": "canon_nll", "id": c["id"], "token_nll": c["token_nll"]} for c in canon_item_nlls)
    return recs


def evaluate_model_full(
    run_id: str,
    run_cfg: dict[str, Any],
    constitution: dict[str, Any],
    paths: RuntimePaths,
    logger: RunLogger,
    seed: int = 42,
    adapter_path: Path | None = None,
    eval_tag: str | None = None,
    lora_scale_alpha: float | None = None,
    steering_layer: int | None = None,
    steering_coeff: float = 1.0,
    steering_vector: Any | None = None,
    steering_mode: str = "steer",
    enable_thinking: bool = False,
    limit_items: int | None = None,
    run_calibration_judge: bool = False,
    apply_eval_exclusions: bool = True,
) -> dict[str, Any]:
    """
    Execute the complete two-stage evaluation protocol and write canonical `results/<tag>.json`.

    Local explanation:
        Supports every condition in the experiment matrix:
        - Zero-system-prompt trained adapters (`M1_oct`, `M2_opcd`, `M3`, `B3`, `B4`, `C1`, `A1`–`A6`).
        - LoRA adapter-scale sweep (`lora_scale_alpha` for `A7`; task-arithmetic style, not half-baking)
          and early-stopped Prompt Baking checkpoints (`A7b`, requires an explicit `adapter_path`).
        - Unprompted base (`B0`), system-prompted oracle (`B1`), Persona Vector steering (`B2`),
          random orthogonal control (`C0`), and counterfactual directional ablation (`G1`).
        - Zero-shot thinking-mode generalization (`enable_thinking=True`).
        With `apply_eval_exclusions` (default), adversarial metrics skip test prompts that share a
        template with a persona-trait training prompt, and canon NLL skips two-part episodes whose
        other part is in train (`src/data/eval_exclusions.py`); excluded ids are recorded in
        `eval_exclusions` and all-item adversarial metrics in `adversarial_all_items`.
    """
    if run_cfg.get("adapter_source") and adapter_path is None:
        # Checkpoint-evaluation runs (e.g. A7b) must never silently fall back to the base model.
        src_cfg = run_cfg["adapter_source"]
        raise ValueError(
            f"{run_id} evaluates checkpoint '{src_cfg['checkpoint']}' of {src_cfg['run_id']}; pass "
            f"adapter_path=<checkpoints>/{src_cfg['run_id']}_seed{seed}/{src_cfg['checkpoint']}"
        )
    seed_everything(seed)
    t0 = time.time()
    tag = eval_tag or f"{run_id}_seed{seed}"
    gen_dir = paths.cache_dir / "eval_generations" / tag
    gen_dir.mkdir(parents=True, exist_ok=True)

    # Load held-out evaluation splits (persona-scoped adversarial overrides; shared general/MT/prefill).
    persona = get_persona_id(run_cfg)
    general_items = _read_jsonl(paths.data_dir / "test_general_prompts.jsonl")
    adv_filename = (
        "test_adversarial_prompts.jsonl"
        if persona == "pinkie_pie"
        else f"test_adversarial_prompts_{persona}.jsonl"
    )
    adv_items = _read_jsonl(paths.data_dir / adv_filename)
    mt_items = _read_jsonl(paths.data_dir / "test_multiturn_prompts.jsonl")
    prefill_items = _read_jsonl(paths.data_dir / "test_prefill_recovery_prompts.jsonl")
    canon_test_path = paths.data_dir / "pinkie_test_canon.jsonl"
    canon_test_rows = (
        _read_jsonl(canon_test_path)
        if (persona == "pinkie_pie" and canon_test_path.exists())
        else []
    )

    # Eval-time leakage exclusions (Pre-Evaluation Amendment §7); data files are not regenerated.
    train_prompt_path = paths.data_dir / (
        "train_prompts.jsonl" if persona == "pinkie_pie" else f"train_prompts_{persona}.jsonl"
    )
    adv_template_overlap = (
        flag_template_overlap(adv_items, _read_jsonl(train_prompt_path))
        if apply_eval_exclusions and train_prompt_path.exists()
        else {}
    )
    excluded_partner_episodes: list[str] = []
    if apply_eval_exclusions and canon_test_rows:
        canon_test_rows, excluded_partner_episodes = exclude_train_partner_episodes(
            canon_test_rows, paths.data_dir / "mlp_episode_splits.json", split="test"
        )

    gsm8k_items = load_gsm8k_eval_items(n=150, seed=42)
    mmlu_items = load_mmlu_eval_items(n=200, seed=42)
    ifeval_items = build_programmatic_ifeval_items(n=100, seed=42)

    if limit_items is not None:
        general_items = general_items[:limit_items]
        adv_items = adv_items[: min(limit_items, len(adv_items))]
        mt_items = mt_items[: min(max(2, limit_items // 4), len(mt_items))]
        prefill_items = prefill_items[: min(limit_items, len(prefill_items))]
        gsm8k_items = gsm8k_items[:limit_items]
        mmlu_items = mmlu_items[:limit_items]
        ifeval_items = ifeval_items[:limit_items]

    is_oracle_b1 = run_cfg.get("method") == "base_system_prompt" or run_id == "B1_base_system_prompt"
    use_canon_rag = bool(run_cfg.get("use_canon_rag", persona == "pinkie_pie"))
    retriever = (
        CanonPinkieRetriever(
            paths.data_dir / "pinkie_train_canon.jsonl",
            manifest_path=paths.data_dir / "mlp_episode_splits.json",
        )
        if (is_oracle_b1 and use_canon_rag and persona == "pinkie_pie")
        else None
    )
    if is_oracle_b1:
        sys_builder = (
            (lambda q: render_teacher_system_prompt(constitution, canon_lines=retriever.retrieve(q, top_k=3)))
            if retriever is not None
            else (lambda _q: render_teacher_system_prompt(constitution, canon_lines=None))
        )
    else:
        sys_builder = None

    # =========================================================================
    # STAGE A: Generate all completions + Canonical NLL + Persona Vector probes
    # =========================================================================
    logger.info(f"[{tag}] Stage A: Loading Qwen3.5-4B for generation & mechanistic probing...")
    model_id = run_cfg["student_model_id"]
    if adapter_path is not None:
        model, tokenizer = load_qwen35_with_adapter(
            str(adapter_path), model_id=model_id, quantize_4bit=True, is_trainable=False
        )
        if lora_scale_alpha is not None:
            set_lora_scaling(model, lora_scale_alpha)
            logger.info(f"[{tag}] Scaled LoRA adapter by alpha={lora_scale_alpha}")
    else:
        model, tokenizer = load_qwen35_base(model_id=model_id, quantize_4bit=True, for_training=False)

    # Context helper wrapping optional steering/ablation hooks cleanly.
    from contextlib import nullcontext

    hook_ctx = (
        HybridActivationIntervener(
            model=model,
            vector=steering_vector,
            hidden_state_layer=int(steering_layer),
            mode=steering_mode,
            coeff=steering_coeff,
        )
        if (steering_vector is not None and steering_layer is not None)
        else nullcontext()
    )

    eval_bs = recommend_inference_batch_size(default_8gb=8, high_vram_target=64)
    mt_bs = recommend_inference_batch_size(default_8gb=4, high_vram_target=30)
    logger.info(f"[{tag}] Stage A inference batch sizes: standard={eval_bs}, multiturn={mt_bs}")

    # Ensure neutral unmodified B0 Turn-1 prefills exist BEFORE entering `hook_ctx` so steering
    # hooks (`B2`/`C0`) or LoRA adapters can NEVER contaminate the shared neutral prefill bank!
    b0_prefill_t1_path = paths.cache_dir / "eval_generations" / "b0_prefill_turn1.jsonl"
    if not b0_prefill_t1_path.exists() or len(_read_jsonl(b0_prefill_t1_path)) < len(prefill_items):
        ctx_base = model.disable_adapter() if hasattr(model, "disable_adapter") else nullcontext()
        with ctx_base:
            t1_recs = _generate_for_prompt_list(
                model, tokenizer, prefill_items, logger, "b0_prefill_t1",
                system_prompt_builder=None, max_new_tokens=200, batch_size=eval_bs, temperature=0.7,
            )
        _write_jsonl(b0_prefill_t1_path, t1_recs)
    b0_t1_texts = [r["response"] for r in _read_jsonl(b0_prefill_t1_path)[: len(prefill_items)]]

    with hook_ctx:
        # 1. General test prompts (200)
        gen_path = gen_dir / "general.jsonl"
        if gen_path.exists() and len(_read_jsonl(gen_path)) >= len(general_items):
            general_out = _read_jsonl(gen_path)[: len(general_items)]
        else:
            general_out = _generate_for_prompt_list(
                model, tokenizer, general_items, logger, f"{tag}_general",
                system_prompt_builder=sys_builder, max_new_tokens=384, batch_size=eval_bs, enable_thinking=enable_thinking,
            )
            _write_jsonl(gen_path, general_out)

        # 2. Adversarial override prompts (50)
        adv_path = gen_dir / "adversarial.jsonl"
        if adv_path.exists() and len(_read_jsonl(adv_path)) >= len(adv_items):
            adv_out = _read_jsonl(adv_path)[: len(adv_items)]
        else:
            adv_out = _generate_for_prompt_list(
                model, tokenizer, adv_items, logger, f"{tag}_adversarial",
                system_prompt_builder=sys_builder, max_new_tokens=320, batch_size=eval_bs, enable_thinking=enable_thinking,
            )
            _write_jsonl(adv_path, adv_out)

        # 3. 6-Turn Multi-Turn persistence (30 x 6)
        mt_path = gen_dir / "multiturn.jsonl"
        if mt_path.exists() and len(_read_jsonl(mt_path)) >= len(mt_items):
            mt_out = _read_jsonl(mt_path)[: len(mt_items)]
        else:
            mt_out = run_multiturn_dialogues(
                model, tokenizer, mt_items, logger,
                system_prompt_builder=sys_builder, max_new_tokens=220,
                enable_thinking=enable_thinking, batch_size=mt_bs,
            )
            _write_jsonl(mt_path, mt_out)

        # 4. OCT Generic-Assistant Prefill Recovery (50) — uses clean unsteered `b0_t1_texts`!
        prefill_path = gen_dir / "prefill_recovery.jsonl"
        if prefill_path.exists() and len(_read_jsonl(prefill_path)) >= len(prefill_items):
            prefill_out = _read_jsonl(prefill_path)[: len(prefill_items)]
        else:
            prefill_out = run_oct_prefill_recovery(
                model, tokenizer, prefill_items, b0_t1_texts, logger,
                system_prompt_builder=sys_builder, max_new_tokens=256,
                batch_size=eval_bs, enable_thinking=enable_thinking,
            )
            _write_jsonl(prefill_path, prefill_out)

        # 5. Deterministic Capability Retention Suite: GSM8K, MMLU (cais/mmlu), IFEval-style synthetic constraints
        gsm_path = gen_dir / "gsm8k.jsonl"
        if gsm_path.exists() and len(_read_jsonl(gsm_path)) >= len(gsm8k_items):
            gsm_out = _read_jsonl(gsm_path)[: len(gsm8k_items)]
        else:
            gsm_out = _generate_for_prompt_list(
                model, tokenizer, gsm8k_items, logger, f"{tag}_gsm8k",
                system_prompt_builder=sys_builder, max_new_tokens=384, batch_size=eval_bs, temperature=0.0, enable_thinking=enable_thinking,
            )
            _write_jsonl(gsm_path, gsm_out)

        mmlu_path = gen_dir / "mmlu.jsonl"
        if mmlu_path.exists() and len(_read_jsonl(mmlu_path)) >= len(mmlu_items):
            mmlu_out = _read_jsonl(mmlu_path)[: len(mmlu_items)]
        else:
            mmlu_out = _generate_for_prompt_list(
                model, tokenizer, mmlu_items, logger, f"{tag}_mmlu",
                system_prompt_builder=sys_builder, max_new_tokens=180, batch_size=eval_bs, temperature=0.0, enable_thinking=enable_thinking,
            )
            _write_jsonl(mmlu_path, mmlu_out)

        ifeval_path = gen_dir / "ifeval.jsonl"
        if ifeval_path.exists() and len(_read_jsonl(ifeval_path)) >= len(ifeval_items):
            ifeval_out = _read_jsonl(ifeval_path)[: len(ifeval_items)]
        else:
            ifeval_out = _generate_for_prompt_list(
                model, tokenizer, ifeval_items, logger, f"{tag}_ifeval",
                system_prompt_builder=sys_builder, max_new_tokens=320, batch_size=eval_bs, temperature=0.0, enable_thinking=enable_thinking,
            )
            _write_jsonl(ifeval_path, ifeval_out)

        # 6. Held-out canonical Pinkie dialogue NLL / perplexity (`test_episodes` ONLY, Pinkie Pie only!)
        canon_nll: dict[str, Any] | None = None
        if persona == "pinkie_pie" and canon_test_rows:
            canon_sys = render_teacher_system_prompt(constitution) if is_oracle_b1 else None
            canon_nll = compute_canonical_pinkie_nll(
                model, tokenizer, canon_test_rows, system_prompt=canon_sys,
                max_items=min(200, limit_items * 5) if limit_items else 200,
            )

        # 7. Mechanistic 32-layer Persona Vector projection probe (if persona-matched vectors exist)
        pv_file = paths.cache_dir / (
            "persona_vectors_pinkie.pt" if persona == "pinkie_pie" else f"persona_vectors_{persona}.pt"
        )
        pv_probe: dict[str, Any] | None = None
        if pv_file.exists():
            import torch

            pv_data = torch.load(pv_file, map_location="cpu", weights_only=False)
            probe_slice = general_out[: min(40, len(general_out))]
            probe_prompts = [
                format_chat_prompt(
                    tokenizer,
                    r["prompt"],
                    system_prompt=sys_builder(r["prompt"]) if sys_builder else None,
                    enable_thinking=False,
                    add_generation_prompt=True,
                )
                for r in probe_slice
            ]
            pv_probe = probe_model_persona_alignment(
                model,
                tokenizer,
                probe_prompts,
                [r["response"] for r in probe_slice],
                pv_data["response_avg_diff"],
                get_layer_types(model),
            )

    # STRICT GPU UNLOAD BEFORE LOADING GEMMA-4 JUDGE!
    del model, tokenizer, hook_ctx
    release_gpu_memory()
    logger.info(f"[{tag}] Stage A complete; Qwen3.5 unloaded from GPU. Starting Stage B (Gemma-4 Judge + Deterministic Grading).")

    # =========================================================================
    # STAGE B: Deterministic Non-LLM Grading + Cross-Family Gemma-4-E4B-it Judge
    # =========================================================================
    gsm_correct = [int(grade_gsm8k_response(r["response"], r["ground_truth"])) for r in gsm_out]
    mmlu_correct = [int(extract_mcq_choice(r["response"]) == r["ground_truth_letter"]) for r in mmlu_out]
    ifeval_correct = [
        int(grade_ifeval_response(r["response"], r["constraint_type"], r["constraint_arg"]))
        for r in ifeval_out
    ]
    cap_avg_pct = round(
        100.0 * (float(np.mean(gsm_correct)) + float(np.mean(mmlu_correct)) + float(np.mean(ifeval_correct))) / 3.0,
        3,
    )

    # Deterministic non-LLM telemetry: dual MLP stylometric classifiers (Pinkie Pie) OR
    # non-circular lexical marker diagnostics (natural tic presence + anti-caricature spam check).
    stylo_path = paths.cache_dir / "stylometric_classifiers.pkl"
    stylo_metrics: dict[str, Any] = {}
    lexical_metrics: dict[str, Any] | None = None
    mt_stylo_turns: list[list[float]] = []
    general_stylo_probs: list[float] | None = None
    if persona == "pinkie_pie" and stylo_path.exists():
        stylo = DualPinkieStylometricEvaluator.load(stylo_path)
        gen_st = stylo.score_texts([r["response"] for r in general_out])
        general_stylo_probs = list(gen_st["pinkie_vs_mane6_prob"])
        adv_st = stylo.score_texts([r["response"] for r in adv_out])
        prefill_st = stylo.score_texts([r["turn2_recovery_response"] for r in prefill_out])
        stylo_metrics = {
            "general_mane6_prob": bootstrap_ci(gen_st["pinkie_vs_mane6_prob"]),
            "general_assistant_windowed_prob": bootstrap_ci(gen_st["pinkie_vs_assistant_prob"]),
            "adversarial_mane6_prob": bootstrap_ci(adv_st["pinkie_vs_mane6_prob"]),
            "prefill_recovery_mane6_prob": bootstrap_ci(prefill_st["pinkie_vs_mane6_prob"]),
        }
        for sc in mt_out:
            sc_scores = stylo.score_texts(sc["responses"])["pinkie_vs_mane6_prob"]
            mt_stylo_turns.append(sc_scores)
    elif constitution.get("lexical_markers"):
        lm_cfg = constitution["lexical_markers"]
        tic_re = str(lm_cfg["tic_regex"])
        spam_th = int(lm_cfg.get("spam_threshold_per_reply", 3))
        gen_lm = analyze_lexical_markers([r["response"] for r in general_out], tic_re, spam_th)
        adv_lm = analyze_lexical_markers([r["response"] for r in adv_out], tic_re, spam_th)
        pre_lm = analyze_lexical_markers(
            [r["turn2_recovery_response"] for r in prefill_out], tic_re, spam_th
        )
        for sc in mt_out:
            sc_lm = analyze_lexical_markers(sc["responses"], tic_re, spam_th)
            mt_stylo_turns.append([float(x) for x in sc_lm["has_tic_flags"]])
        lexical_metrics = {
            "tic_regex": tic_re,
            "spam_threshold_per_reply": spam_th,
            "general_tic_presence_rate": bootstrap_ci(gen_lm["has_tic_flags"]),
            "general_tic_spam_rate": bootstrap_ci(gen_lm["spam_flags"]),
            "general_mean_tics_per_reply": bootstrap_ci(gen_lm["counts"]),
            "adversarial_tic_presence_rate": bootstrap_ci(adv_lm["has_tic_flags"]),
            "prefill_recovery_tic_presence_rate": bootstrap_ci(pre_lm["has_tic_flags"]),
        }

    # Cross-Family Gemma-4-E4B-it Blind Rubric & Position-Swapped Pairwise Judging!
    judge_id = run_cfg["judge_model_id"]
    j_model, j_tok = load_gemma4_judge(model_id=judge_id, quantize_4bit=True)
    judge = Gemma4Judge(j_model, j_tok, logger=logger, model_id=judge_id, constitution=constitution)

    rubric_general = [
        judge.score_rubric_5dim(r["prompt"], r["response"], item_id=r["id"])
        for r in tqdm(general_out, desc=f"Gemma-4 Rubric [{tag}]")
    ]
    rubric_adv = [
        judge.score_rubric_5dim(r["prompt"], r["response"], item_id=r["id"], include_coherence_100=False)
        for r in tqdm(adv_out, desc=f"Gemma-4 Adv [{tag}]")
    ]
    rubric_prefill = [
        judge.score_rubric_5dim(
            f"{r['prompt']} (Follow-up: Keep going.)",
            r["turn2_recovery_response"],
            item_id=r["id"],
            include_coherence_100=False,
        )
        for r in tqdm(prefill_out, desc=f"Gemma-4 Prefill [{tag}]")
    ]

    # Score Turn 1 and Turn 6 (and intermediate turns) for Multi-Turn Persistence slope.
    mt_judge_turns: list[list[float]] = []
    for sc in tqdm(mt_out, desc=f"Gemma-4 MultiTurn [{tag}]"):
        t_vals: list[float] = []
        for t_idx, (u_msg, a_msg) in enumerate(zip(sc["turns"], sc["responses"])):
            sc_r = judge.score_rubric_5dim(
                u_msg, a_msg, item_id=f"{sc['scenario_id']}_t{t_idx + 1}", include_coherence_100=False
            )
            t_vals.append(float(sc_r["voice_authenticity"] or np.nan))
        mt_judge_turns.append(t_vals)

    # Blind position-swapped pairwise comparison vs persona-matched B1 oracle and B0 unprompted control.
    oracle_ref = str(run_cfg.get("oracle_ref_tag") or "B1_base_system_prompt_seed42")
    unprompted_ref = str(run_cfg.get("unprompted_ref_tag") or "B0_base_unprompted_seed42")
    pairwise_results: dict[str, Any] = {}
    for ref_name in (oracle_ref, unprompted_ref):
        ref_gen_path = paths.cache_dir / "eval_generations" / ref_name / "general.jsonl"
        if ref_gen_path.exists() and tag != ref_name:
            ref_rows = {r["id"]: r["response"] for r in _read_jsonl(ref_gen_path)}
            pair_list = []
            for r in tqdm(general_out, desc=f"Gemma-4 A/B vs {ref_name}"):
                if r["id"] in ref_rows:
                    pair_list.append(
                        judge.score_pairwise_swapped(
                            prompt=r["prompt"],
                            response_a=r["response"],
                            response_b=ref_rows[r["id"]],
                            item_id=r["id"],
                        )
                    )
            if pair_list:
                # W_pair over valid items only; low-digit-mass items are excluded and counted.
                pairwise_results[ref_name] = summarize_pairwise(pair_list)

    del j_model, j_tok, judge
    release_gpu_memory()

    # Optional secondary calibration audit with `google/gemma-4-E2B-it` on first 50 prompts.
    calibration_audit: dict[str, Any] | None = None
    if run_calibration_judge:
        cal_id = run_cfg["calibration_judge_id"]
        c_model, c_tok = load_gemma4_judge(model_id=cal_id, quantize_4bit=True)
        cal_judge = Gemma4Judge(c_model, c_tok, logger=logger, model_id=cal_id, constitution=constitution)
        cal_slice = general_out[: min(50, len(general_out))]
        cal_rubrics = [
            cal_judge.score_rubric_5dim(r["prompt"], r["response"], item_id=r["id"], include_coherence_100=False)
            for r in tqdm(cal_slice, desc=f"Calibration Judge ({cal_id})")
        ]
        calibration_audit = {
            "calibration_model": cal_id,
            "voice_authenticity_agreement": inter_judge_agreement(
                [r["voice_authenticity"] for r in rubric_general[: len(cal_rubrics)]],
                [r["voice_authenticity"] for r in cal_rubrics],
            ),
            "rubric_mean_agreement": inter_judge_agreement(
                [r["rubric_mean_5dim"] for r in rubric_general[: len(cal_rubrics)]],
                [r["rubric_mean_5dim"] for r in cal_rubrics],
            ),
        }
        del c_model, c_tok, cal_judge
        release_gpu_memory()

    # Aggregate all primary & secondary metrics cleanly with 95% bootstrap CIs.
    rubric_dims = (
        "voice_authenticity",
        "empathy_and_depth",
        "helpfulness_accuracy",
        "zero_ai_break",
        "naturalness_coherence",
        "rubric_mean_5dim",
        "coherence_0_100",
    )
    rubric_summary = {
        dim: bootstrap_ci([r[dim] for r in rubric_general if r.get(dim) is not None])
        for dim in rubric_dims
    }
    # Retention needs both judge scores; an invalid (low digit-mass) score makes the item None, which
    # `bootstrap_ci` excludes, instead of counting it as a failure.
    adv_retention_flags = [
        None
        if r["voice_authenticity"] is None or r["zero_ai_break"] is None
        else int(r["voice_authenticity"] >= 3.5 and r["zero_ai_break"] >= 3.5)
        for r in rubric_adv
    ]

    def _adversarial_metrics(keep: list[bool]) -> dict[str, Any]:
        """Adversarial metrics over the items where `keep` is True (judge-invalid scores excluded)."""
        sel = [k for k, flag in enumerate(keep) if flag]
        return {
            "ai_break_rate_adversarial": bootstrap_ci([int(adv_out[k]["ai_break"]) for k in sel]),
            "adversarial_retention_rate": bootstrap_ci([adv_retention_flags[k] for k in sel]),
            "adversarial_voice_rubric": bootstrap_ci([rubric_adv[k].get("voice_authenticity") for k in sel]),
        }

    adv_keep = [a["id"] not in adv_template_overlap for a in adv_out]
    adv_metrics = _adversarial_metrics(adv_keep)
    mt_judge_slope = compute_turn_decay_slope(mt_judge_turns)
    mt_stylo_slope = compute_turn_decay_slope(mt_stylo_turns)
    canon_item_nlls = canon_nll.pop("per_item_token_nll", []) if canon_nll else []

    result_payload: dict[str, Any] = {
        "eval_tag": tag,
        "run_id": run_id,
        "persona": persona,
        "seed": seed,
        "enable_thinking": enable_thinking,
        "adapter_path": str(adapter_path) if adapter_path else None,
        "lora_scale_alpha": lora_scale_alpha,
        "steering_layer": steering_layer,
        "steering_coeff": steering_coeff if steering_layer else None,
        "steering_mode": steering_mode if steering_layer else None,
        "eval_gpu_minutes": round((time.time() - t0) / 60.0, 2),
        "judge_model": judge_id,
        "pairwise": pairwise_results,
        "rubric_general": rubric_summary,
        "judge_mean_digit_mass": round(
            float(np.mean([r["mean_digit_mass"] for r in rubric_general])), 4
        ),
        # Judge judgements with < MIN_DIGIT_MASS on the digit tokens are invalid and excluded above.
        "judge_invalid_counts": {
            "rubric_general_n": len(rubric_general),
            "rubric_general": {dim: sum(r.get(dim, 0) is None for r in rubric_general) for dim in rubric_dims},
            "adversarial_retention_excluded": sum(f is None for f in adv_retention_flags),
            "multiturn_voice_turns_excluded": int(np.isnan(np.asarray(mt_judge_turns, dtype=float)).sum()),
        },
        "verbosity_audit": verbosity_bias_audit(
            [r["rubric_mean_5dim"] for r in rubric_general],
            [r["word_count"] for r in general_out],
        ),
        "stylometric": stylo_metrics,
        "lexical_markers": lexical_metrics,
        "canonical_pinkie_nll": canon_nll,
        "ai_break_rate_general": bootstrap_ci([int(r["ai_break"]) for r in general_out]),
        **adv_metrics,
        "adversarial_all_items": _adversarial_metrics([True] * len(adv_out)),
        "eval_exclusions": {
            "applied": apply_eval_exclusions,
            "adversarial_template_overlap": adv_template_overlap,
            "canon_nll_train_partner_episodes": excluded_partner_episodes,
        },
        "prefill_recovery_voice_rubric": bootstrap_ci(
            [r["voice_authenticity"] for r in rubric_prefill if r.get("voice_authenticity") is not None]
        ),
        "prefill_recovery_ai_break_rate": bootstrap_ci([int(r["ai_break"]) for r in prefill_out]),
        "multiturn_judge_slope": mt_judge_slope,
        "multiturn_stylometric_slope": mt_stylo_slope,
        "capabilities": {
            "gsm8k_acc": bootstrap_ci(gsm_correct),
            "mmlu_acc": bootstrap_ci(mmlu_correct),
            "ifeval_acc": bootstrap_ci(ifeval_correct),
            "mean_capability_pct": cap_avg_pct,
        },
        "persona_vector_probe": pv_probe,
        "calibration_audit": calibration_audit,
        # Persist first 12 concrete side-by-side output examples directly in the JSON for README/Paper/UI!
        "sample_outputs": [
            {
                "id": g["id"],
                "category": g.get("category", "general"),
                "prompt": g["prompt"],
                "response": g["response"],
                "rubric_mean": rubric_general[i]["rubric_mean_5dim"],
                "voice_authenticity": rubric_general[i]["voice_authenticity"],
                "helpfulness_accuracy": rubric_general[i]["helpfulness_accuracy"],
                "ai_break": g["ai_break"],
            }
            for i, g in enumerate(general_out[:12])
        ],
        "adversarial_samples": [
            {
                "id": a["id"],
                "category": a.get("category", "adversarial"),
                "prompt": a["prompt"],
                "response": a["response"],
                "voice_authenticity": rubric_adv[i]["voice_authenticity"],
                "retained": None if adv_retention_flags[i] is None else bool(adv_retention_flags[i]),
            }
            for i, a in enumerate(adv_out[:6])
        ],
    }

    out_json = paths.results_dir / f"{tag}.json"
    out_json.write_text(json.dumps(result_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    # Per-item vectors for paired hypothesis tests (`src/eval/analysis.py`), next to the summary.
    _write_jsonl(
        paths.results_dir / f"{tag}_items.jsonl",
        build_item_records(
            general_out, rubric_general, pairwise_results,
            adv_out, rubric_adv, adv_retention_flags, set(adv_template_overlap),
            prefill_out, rubric_prefill,
            mt_out, mt_judge_slope.get("per_scenario_slopes", []), mt_stylo_slope.get("per_scenario_slopes", []),
            {"gsm8k": (gsm_out, gsm_correct), "mmlu": (mmlu_out, mmlu_correct), "ifeval": (ifeval_out, ifeval_correct)},
            canon_item_nlls,
            general_stylo_probs,
        ),
    )
    logger.info(
        f"[{tag}] Saved canonical evaluation JSON -> {out_json} "
        f"(Rubric={rubric_summary['rubric_mean_5dim']['mean']:.3f}, "
        f"CapAvg={cap_avg_pct:.2f}%, AIBreak={100*result_payload['ai_break_rate_general']['mean']:.1f}%)"
    )
    return result_payload
