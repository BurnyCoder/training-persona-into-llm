"""
Abstracted top-level pipeline orchestrator (`src/pipeline.py`).

Global context:
    Provides one clean, readable CLI wrapper calling modular phases across `src/data`,
    `src/training`, `src/interp`, `src/eval`, `src/dashboard`, and `src/reporting`:
      - `prepare-data`          : Download MLP corpus (80/10/10 episode split) + leak-free prompt pools
      - `train-stylometric-clf` : Fit & verify dual episode-held-out stylometric classifiers
      - `train`                 : Train any configured run (`M1_oct`, `M2_opcd`, `M3`, `B3`, `B4`, `C1`, `A1`–`A6`)
      - `eval`                  : Run two-stage GPU-safe evaluation (Qwen3.5 gen -> Gemma-4 judge + non-LLM suites)
      - `extract-persona-vectors`: Extract quality-filtered 32-layer Pinkie & Twilight Persona Vectors
      - `eval-steering`         : Sweep & evaluate `B2_activation_steering` and `C0_random_vector_control`
      - `eval-half-baking`      : Run `A7_half_baking_sweep` adapter scaling sweep
      - `eval-thinking-ablate`  : Run `G1_thinking_mode_eval` (`enable_thinking=True` + directional ablation)
      - `publish-hf`            : Upload trained adapter + card to Hugging Face collection
      - `publish-data`          : Export the published runs' OCT training data as a HF dataset (+ card)
      - `build-reports`         : Single-command regeneration of all tables, figures, and GitHub Pages JSON
      - `dashboard`             : Launch local FastAPI real-time training monitor & Chat UI (`http://127.0.0.1:8765`)
      - `chat`                  : Interactive zero-system-prompt terminal REPL with any Pinkie Pie checkpoint
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.data.canon_retriever import CanonPinkieRetriever
from src.data.mlp_corpus import prepare_mlp_corpus
from src.data.prompt_pool import prepare_persona_prompt_pools, prepare_prompt_pools
from src.data.teacher_cache import generate_batch_text
from src.eval.gemma_judge import Gemma4Judge, summarize_pairwise
from src.eval.harness import evaluate_model_full
from src.eval.robustness import analyze_lexical_markers
from src.eval.stats import across_seed_summary
from src.eval.stylometric_clf import DualPinkieStylometricEvaluator, train_dual_stylometric_classifiers
from src.interp.persona_vectors import (
    NEUTRAL_ASSISTANT_SYSTEM_PROMPT,
    HybridActivationIntervener,
    extract_persona_vectors,
    make_random_orthogonal_vector,
)
from src.reporting.build_all import build_all_reports
from src.reporting.hf_publish import publish_adapter_to_hf
from src.training.oct import ensure_oct_dpo_cache, train_oct_pipeline
from src.training.opcd import train_opcd
from src.training.prompt_baking import train_prompt_baking
from src.training.sft_baselines import train_sft_baseline
from src.utils.config import (
    get_persona_id,
    get_run_config,
    load_constitution,
    load_constitution_for_run,
    load_env_and_paths,
    load_experiments_config,
    render_teacher_system_prompt,
)
from src.utils.logging_utils import RunLogger
from src.utils.model_loader import (
    format_chat_prompt,
    get_layer_types,
    load_gemma4_judge,
    load_qwen35_base,
    release_gpu_memory,
)
from src.utils.seed import seed_everything


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cmd_prepare_data(args: argparse.Namespace) -> None:
    """Phase: Download canonical corpora (when applicable) and build leak-free prompt pools."""
    paths = load_env_and_paths()
    exp_cfg = load_experiments_config()
    persona = str(getattr(args, "persona", "pinkie_pie") or "pinkie_pie")
    constitution = load_constitution(persona=persona)
    logger = RunLogger(f"prepare_data_{persona}", paths.logs_dir, paths.live_dir, echo_llm_io=False)

    seed = int(exp_cfg["defaults"]["seed"])
    seed_everything(seed)
    data_cfg = exp_cfg["data"]
    pc = data_cfg["prompt_counts"]

    if persona != "pinkie_pie":
        logger.info(f"Preparing leak-free persona prompt pools for '{persona}' (Pure Constitutional OCT)...")
        pool_manifest = prepare_persona_prompt_pools(
            constitution=constitution,
            data_dir=paths.data_dir,
            persona=persona,
            n_train=int(pc["train"]),
            seed=seed,
        )
        logger.info(f"Persona prompt pool manifest ({persona}): {json.dumps(pool_manifest['counts'])}")
        return

    logger.info("Step 1/2: Preparing episode-grouped canonical MLP corpus...")
    mlp_manifest = prepare_mlp_corpus(
        csv_url=data_cfg["mlp_csv_url"],
        data_dir=paths.data_dir,
        train_ratio=float(data_cfg["episode_split_ratios"]["train"]),
        val_ratio=float(data_cfg["episode_split_ratios"]["val"]),
        seed=seed,
    )
    logger.info(f"MLP corpus manifest: {json.dumps(mlp_manifest['counts'])}")

    logger.info("Step 2/2: Preparing leak-free general, adversarial, multi-turn & prefill prompt pools...")
    pool_manifest = prepare_prompt_pools(
        constitution=constitution,
        data_dir=paths.data_dir,
        n_train=int(pc["train"]),
        n_val=int(pc["val"]),
        n_test_general=int(pc["test_general"]),
        n_test_prefill=int(pc["test_prefill_recovery"]),
        seed=seed,
    )
    logger.info(f"Prompt pool manifest: {json.dumps(pool_manifest['counts'])}")


def cmd_train_stylometric_clf(args: argparse.Namespace) -> None:
    """Phase: Train and verify dual length-deconfounded episode-held-out stylometric classifiers."""
    paths = load_env_and_paths()
    logger = RunLogger("stylometric_clf", paths.logs_dir, paths.live_dir, echo_llm_io=False)

    # Use cached neutral base assistant responses if available for length-windowed Head 2.
    neutral_texts: list[str] = []
    for neutral_cache in (
        paths.cache_dir / "oct_dpo_pairs.jsonl",
        paths.cache_dir / "b0_unprompted_rejected.jsonl",
    ):
        if neutral_cache.exists():
            neutral_texts = [
                r["rejected_text"] for r in _read_jsonl(neutral_cache) if r.get("rejected_text")
            ]
            if neutral_texts:
                break

    save_path = paths.cache_dir / "stylometric_classifiers.pkl"
    evaluator = train_dual_stylometric_classifiers(
        data_dir=paths.data_dir,
        neutral_assistant_texts=neutral_texts or None,
        save_path=save_path,
    )
    (paths.results_dir / "stylometric_clf_validation.json").write_text(
        json.dumps(evaluator.metrics, indent=2), encoding="utf-8"
    )
    logger.info(f"Saved stylometric classifiers -> {save_path} | metrics={json.dumps(evaluator.metrics)}")


def cmd_prepare_dpo_cache(args: argparse.Namespace) -> None:
    """Phase: Generate and audit Stage-1 OCT DPO pairs without launching model training (CPU-only for OpenRouter)."""
    paths = load_env_and_paths()
    run_cfg = get_run_config(args.run_id)
    constitution = load_constitution_for_run(run_cfg)
    logger = RunLogger(
        f"prepare_dpo_cache_{args.run_id}",
        paths.logs_dir,
        paths.live_dir,
        echo_llm_io=False,
    )
    _, audit = ensure_oct_dpo_cache(
        run_cfg=run_cfg,
        constitution=constitution,
        paths=paths,
        logger=logger,
        recovery_passes_override=args.recovery_passes,
    )
    logger.info(f"OCT DPO cache ready: {json.dumps(audit, indent=2)}")
    print(json.dumps(audit, indent=2))


def cmd_train(args: argparse.Namespace) -> None:
    """Phase: Train any configured model (`M1_oct`, `M1_oct_nanachi`, `M2_opcd`, `M3`, `B3`, `B4`, `C1`, `A1`-`A6`)."""
    paths = load_env_and_paths()
    run_cfg = get_run_config(args.run_id)
    constitution = load_constitution_for_run(run_cfg)
    persona = get_persona_id(run_cfg)
    seed = int(args.seed)

    # Allow CLI overrides for `S2_hparam_sensitivity` rank/LR sweeps.
    if args.lora_r is not None:
        run_cfg["lora_r"] = args.lora_r
        run_cfg["lora_alpha"] = args.lora_r * 2
    if args.learning_rate is not None:
        run_cfg["learning_rate"] = args.learning_rate

    logger = RunLogger(f"{args.run_id}_seed{seed}", paths.logs_dir, paths.live_dir)
    stylo_fn = None
    probe_metric_name = "val_stylometric_pinkie_prob"
    if persona == "pinkie_pie":
        stylo_path = paths.cache_dir / "stylometric_classifiers.pkl"
        if stylo_path.exists():
            stylo_fn = DualPinkieStylometricEvaluator.load(stylo_path).mean_pinkie_prob
    elif constitution.get("lexical_markers"):
        lm_cfg = constitution["lexical_markers"]
        tic_re = str(lm_cfg["tic_regex"])
        spam_th = int(lm_cfg.get("spam_threshold_per_reply", 3))
        stylo_fn = lambda texts: analyze_lexical_markers(texts, tic_re, spam_th)["tic_presence_rate"]
        probe_metric_name = f"val_{persona}_tic_rate"

    method = run_cfg["method"]
    if method in ("oct", "oct_dpo_only", "oct_introspection_only", "opcd_plus_introspection"):
        summary = train_oct_pipeline(
            run_cfg,
            constitution,
            paths,
            logger,
            seed=seed,
            max_steps_override=args.max_steps,
            stylometric_scorer=stylo_fn,
            stage=str(getattr(args, "stage", "all") or "all"),
            probe_metric_name=probe_metric_name,
        )
    elif method == "opcd":
        summary = train_opcd(
            run_cfg, constitution, paths, logger, seed=seed,
            max_steps_override=args.max_steps, stylometric_scorer=stylo_fn,
        )
    elif method == "prompt_baking":
        summary = train_prompt_baking(
            run_cfg, constitution, paths, logger, seed=seed,
            max_steps_override=args.max_steps, stylometric_scorer=stylo_fn,
        )
    elif method in ("sft_mlp_scripts", "sft_neutral_control", "sft_offpolicy_distill"):
        summary = train_sft_baseline(
            run_cfg, constitution, paths, logger, seed=seed,
            max_steps_override=args.max_steps, stylometric_scorer=stylo_fn,
        )
    else:
        raise ValueError(f"Run {args.run_id} (method={method}) is not a trainable run.")

    logger.info(f"Training completed: {json.dumps(summary, indent=2)}")


def cmd_eval(args: argparse.Namespace) -> None:
    """Phase: Run full two-stage GPU-safe evaluation (Qwen3.5 generation -> Gemma-4 judge + benchmarks)."""
    paths = load_env_and_paths()
    run_cfg = get_run_config(args.run_id)
    constitution = load_constitution_for_run(run_cfg)
    seed = int(args.seed)
    tag = args.eval_tag or f"{args.run_id}_seed{seed}"
    logger = RunLogger(f"eval_{tag}", paths.logs_dir, paths.live_dir)

    adapter_path: Path | None = None
    if args.adapter_path:
        adapter_path = Path(args.adapter_path)
    elif run_cfg.get("trainable", True):
        candidate = paths.checkpoints_dir / f"{args.run_id}_seed{seed}" / "final_adapter"
        if not candidate.exists():
            raise FileNotFoundError(f"Expected trained adapter at {candidate}")
        adapter_path = candidate

    evaluate_model_full(
        run_id=args.run_id,
        run_cfg=run_cfg,
        constitution=constitution,
        paths=paths,
        logger=logger,
        seed=seed,
        adapter_path=adapter_path,
        eval_tag=tag,
        lora_scale_alpha=args.lora_scale_alpha,
        enable_thinking=bool(args.enable_thinking),
        limit_items=args.limit_items,
        run_calibration_judge=bool(args.run_calibration_judge),
    )


def cmd_extract_persona_vectors(args: argparse.Namespace) -> None:
    """Phase: Extract quality-filtered 32-layer Pinkie Pie & contrastive Twilight Persona Vectors."""
    import torch

    paths = load_env_and_paths()
    exp_cfg = load_experiments_config()
    constitution = load_constitution()
    logger = RunLogger("extract_persona_vectors", paths.logs_dir, paths.live_dir)

    val_prompts = _read_jsonl(paths.data_dir / "val_prompts.jsonl")[: int(args.n_pairs)]
    model_id = exp_cfg["defaults"]["student_model_id"]
    judge_id = exp_cfg["defaults"]["judge_model_id"]
    retriever = CanonPinkieRetriever(
        paths.data_dir / "pinkie_train_canon.jsonl",
        manifest_path=paths.data_dir / "mlp_episode_splits.json",
    )

    # 1. Generate pos (Pinkie prompted), neg (neutral-assistant prompted), and contrastive (Twilight
    # prompted) responses. Negatives get a system instruction of the same kind as the positives
    # (upstream persona_vectors `eval/eval_persona.py` L146-155), so the contrast is persona vs.
    # neutral persona, not "long system prompt present" vs. "no system turn".
    model, tokenizer = load_qwen35_base(model_id=model_id, quantize_4bit=True, for_training=False)
    pos_prompts = [
        format_chat_prompt(
            tokenizer,
            p["prompt"],
            system_prompt=render_teacher_system_prompt(constitution, canon_lines=retriever.retrieve(p["prompt"], top_k=3)),
            enable_thinking=False,
        )
        for p in val_prompts
    ]
    neg_prompts = [
        format_chat_prompt(tokenizer, p["prompt"], system_prompt=NEUTRAL_ASSISTANT_SYSTEM_PROMPT, enable_thinking=False)
        for p in val_prompts
    ]
    twi_sys = constitution["contrastive_character"]["system_prompt"]
    twi_prompts = [
        format_chat_prompt(tokenizer, p["prompt"], system_prompt=twi_sys, enable_thinking=False)
        for p in val_prompts
    ]

    pos_resps = generate_batch_text(model, tokenizer, pos_prompts, max_new_tokens=200, temperature=0.7)
    neg_resps = generate_batch_text(model, tokenizer, neg_prompts, max_new_tokens=200, temperature=0.7)
    twi_resps = generate_batch_text(model, tokenizer, twi_prompts, max_new_tokens=200, temperature=0.7)
    del model, tokenizer
    release_gpu_memory()

    # 2. Score pos & neg pairs with Gemma-4 judge for quality-filtered extraction (`generate_vec.py`).
    j_model, j_tok = load_gemma4_judge(model_id=judge_id, quantize_4bit=True)
    judge = Gemma4Judge(j_model, j_tok, logger=logger, model_id=judge_id)
    pos_rub = [judge.score_rubric_5dim(p["prompt"], r, item_id=f"pv_pos_{i}") for i, (p, r) in enumerate(zip(val_prompts, pos_resps))]
    neg_rub = [judge.score_rubric_5dim(p["prompt"], r, item_id=f"pv_neg_{i}") for i, (p, r) in enumerate(zip(val_prompts, neg_resps))]
    del j_model, j_tok, judge
    release_gpu_memory()

    # 3. Reload base Qwen3.5 and extract 32-layer residual-stream mean differences.
    model, tokenizer = load_qwen35_base(model_id=model_id, quantize_4bit=True, for_training=False)
    pinkie_pv = extract_persona_vectors(
        model,
        tokenizer,
        pos_prompts=pos_prompts,
        pos_responses=pos_resps,
        neg_prompts=neg_prompts,
        neg_responses=neg_resps,
        pos_scores=[float(x["voice_authenticity"] or 0.0) for x in pos_rub],
        neg_scores=[float(x["voice_authenticity"] or 5.0) for x in neg_rub],
        pos_coherence=[float(x["coherence_0_100"] or 0.0) for x in pos_rub],
        neg_coherence=[float(x["coherence_0_100"] or 0.0) for x in neg_rub],
    )
    twilight_pv = extract_persona_vectors(
        model, tokenizer, pos_prompts=twi_prompts, pos_responses=twi_resps,
        neg_prompts=neg_prompts, neg_responses=neg_resps,
    )
    del model, tokenizer
    release_gpu_memory()

    torch.save(pinkie_pv, paths.cache_dir / "persona_vectors_pinkie.pt")
    torch.save(twilight_pv, paths.cache_dir / "persona_vectors_twilight.pt")

    # Compute layer-wise cosine similarity between Pinkie and Twilight vectors (specificity check!).
    cos_per_layer = [
        round(
            float(
                torch.nn.functional.cosine_similarity(
                    pinkie_pv["response_avg_diff"][l].unsqueeze(0),
                    twilight_pv["response_avg_diff"][l].unsqueeze(0),
                ).item()
            ),
            4,
        )
        for l in range(1, pinkie_pv["response_avg_diff"].shape[0])
    ]
    pv_meta = {
        "effective_pair_count": pinkie_pv["effective_pair_count"],
        "total_candidate_pairs": pinkie_pv["total_candidate_pairs"],
        "pairs_passing_filter": pinkie_pv["pairs_passing_filter"],
        "filter_fallback": pinkie_pv["filter_fallback"],
        "negative_system_prompt": NEUTRAL_ASSISTANT_SYSTEM_PROMPT,
        "layer_types": pinkie_pv["layer_types"],
        "pinkie_vs_twilight_cosine_by_layer": cos_per_layer,
    }
    (paths.results_dir / "persona_vectors_summary.json").write_text(json.dumps(pv_meta, indent=2), encoding="utf-8")
    logger.info(f"Extracted Persona Vectors -> {paths.cache_dir / 'persona_vectors_pinkie.pt'} | effective={pinkie_pv['effective_pair_count']}/{pinkie_pv['total_candidate_pairs']}")


def cmd_eval_steering(args: argparse.Namespace) -> None:
    """Phase: Empirically sweep (layer, alpha) on `val_prompts.jsonl` and evaluate `B2` & `C0`."""
    import torch

    paths = load_env_and_paths()
    constitution = load_constitution()
    pv_data = torch.load(paths.cache_dir / "persona_vectors_pinkie.pt", map_location="cpu", weights_only=False)
    vecs = pv_data["response_avg_diff"]  # (33, D)
    b2_cfg = get_run_config("B2_activation_steering")

    if args.layer is not None and args.alpha is not None:
        best_layer = int(args.layer)
        best_alpha = float(args.alpha)
    else:
        # Empirical validation sweep across hybrid layers (DeltaNet + Full-Attention) & alphas.
        sweep_logger = RunLogger("sweep_B2_steering", paths.logs_dir, paths.live_dir)
        val_prompts = _read_jsonl(paths.data_dir / "val_prompts.jsonl")[:16]
        stylo = DualPinkieStylometricEvaluator.load(paths.cache_dir / "stylometric_classifiers.pkl")
        model, tokenizer = load_qwen35_base(
            model_id=b2_cfg["student_model_id"], quantize_4bit=True, for_training=False
        )
        rendered_val = [
            format_chat_prompt(tokenizer, p["prompt"], system_prompt=None, enable_thinking=False)
            for p in val_prompts
        ]
        # `hidden_states[L]` is the OUTPUT of block L-1 (index 0 = embeddings), so with Qwen3.5-4B's
        # layout (full_attention iff (block+1) % 4 == 0) 12/16/20/24/28 are full-attention outputs
        # (blocks 11/15/19/23/27) and 10/14/18 are Gated DeltaNet outputs (blocks 9/13/17). The block
        # type is read from `text_config.layer_types` and logged per row. hidden_states[32] would be
        # the post-final-norm state, not the raw output of layers[31], so it is not a candidate.
        candidate_layers = [10, 12, 14, 16, 18, 20, 24, 28]
        block_types = get_layer_types(model)
        candidate_alphas = [float(a) for a in b2_cfg.get("alpha_sweep", [0.5, 1.0, 1.5, 2.0, 2.5])]
        sweep_rows: list[dict[str, Any]] = []
        best_score = -1.0
        best_layer, best_alpha = 20, 1.5
        for layer in candidate_layers:
            for alpha in candidate_alphas:
                with HybridActivationIntervener(model, vecs[layer], hidden_state_layer=layer, mode="steer", coeff=alpha):
                    outs = generate_batch_text(model, tokenizer, rendered_val, max_new_tokens=128, temperature=0.7)
                mean_p = stylo.mean_pinkie_prob(outs)
                # Penalize degenerate repetition/empty replies heuristically via unique-token ratio.
                uniq_ratios = [len(set(o.lower().split())) / max(len(o.split()), 1) for o in outs]
                mean_uniq = sum(uniq_ratios) / max(len(uniq_ratios), 1)
                eff_score = mean_p if mean_uniq >= 0.45 else 0.0
                row = {
                    "layer": layer,
                    "block_type": block_types[layer - 1],
                    "alpha": alpha,
                    "val_stylo_pinkie_prob": round(mean_p, 4),
                    "mean_unique_word_ratio": round(mean_uniq, 4),
                    "selection_score": round(eff_score, 4),
                }
                sweep_rows.append(row)
                sweep_logger.info(f"B2 val sweep: {json.dumps(row)}")
                if eff_score > best_score:
                    best_score = eff_score
                    best_layer, best_alpha = layer, alpha
        del model, tokenizer
        release_gpu_memory()
        (paths.results_dir / "b2_steering_sweep.json").write_text(
            json.dumps({"best_layer": best_layer, "best_alpha": best_alpha, "grid": sweep_rows}, indent=2),
            encoding="utf-8",
        )
        sweep_logger.info(f"Selected empirical B2 optimum on val_prompts: layer={best_layer}, alpha={best_alpha}")

    # Evaluate B2_activation_steering
    b2_logger = RunLogger("eval_B2_activation_steering", paths.logs_dir, paths.live_dir)
    evaluate_model_full(
        run_id="B2_activation_steering",
        run_cfg=b2_cfg,
        constitution=constitution,
        paths=paths,
        logger=b2_logger,
        seed=42,
        steering_layer=best_layer,
        steering_coeff=best_alpha,
        steering_vector=vecs[best_layer],
        steering_mode="steer",
        limit_items=args.limit_items,
    )

    # Evaluate C0_random_vector_control (norm-matched orthogonal vector at exact same layer/alpha)
    # once per configured seed: each seed draws a different random direction AND sampling seed, and
    # writes `results/C0_random_vector_control_seed<s>.json`; the across-seed spread is saved too.
    c0_cfg = get_run_config("C0_random_vector_control")
    c0_per_seed: dict[int, dict[str, Any]] = {}
    for c0_seed in [int(s) for s in c0_cfg.get("seeds", [42])]:
        c0_logger = RunLogger(f"eval_C0_random_vector_control_seed{c0_seed}", paths.logs_dir, paths.live_dir)
        c0_per_seed[c0_seed] = evaluate_model_full(
            run_id="C0_random_vector_control",
            run_cfg=c0_cfg,
            constitution=constitution,
            paths=paths,
            logger=c0_logger,
            seed=c0_seed,
            steering_layer=best_layer,
            steering_coeff=best_alpha,
            steering_vector=make_random_orthogonal_vector(vecs[best_layer], seed=c0_seed),
            steering_mode="steer",
            limit_items=args.limit_items,
        )
    (paths.results_dir / "C0_random_vector_control_across_seeds.json").write_text(
        json.dumps(
            {
                "steering_layer": best_layer,
                "steering_coeff": best_alpha,
                "seeds": sorted(c0_per_seed),
                "per_seed_eval_tags": {s: r.get("eval_tag") for s, r in c0_per_seed.items()},
                "across_seed": across_seed_summary(c0_per_seed),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def cmd_backfill_pairwise(args: argparse.Namespace) -> None:
    """Phase: Backfill blind position-swapped Gemma-4 A/B pairwise results + head-to-head matrix."""
    from tqdm import tqdm

    paths = load_env_and_paths()
    exp_cfg = load_experiments_config()
    judge_id = exp_cfg["defaults"]["judge_model_id"]
    logger = RunLogger("backfill_pairwise", paths.logs_dir, paths.live_dir)

    j_model, j_tok = load_gemma4_judge(model_id=judge_id, quantize_4bit=True)
    judges_by_persona: dict[str, Gemma4Judge] = {}

    def _get_judge(persona: str) -> Gemma4Judge:
        if persona not in judges_by_persona:
            const = load_constitution(persona=persona)
            judges_by_persona[persona] = Gemma4Judge(
                j_model, j_tok, logger=logger, model_id=judge_id, constitution=const
            )
        return judges_by_persona[persona]

    def _run_pair(tag_a: str, tag_b: str, persona: str = "pinkie_pie") -> dict[str, Any] | None:
        pa = paths.cache_dir / "eval_generations" / tag_a / "general.jsonl"
        pb = paths.cache_dir / "eval_generations" / tag_b / "general.jsonl"
        if not pa.exists() or not pb.exists() or tag_a == tag_b:
            return None
        judge = _get_judge(persona)
        rows_a = _read_jsonl(pa)
        rows_b = {r["id"]: r["response"] for r in _read_jsonl(pb)}
        pair_list = []
        for r in tqdm(rows_a, desc=f"A/B {tag_a} vs {tag_b}"):
            if r["id"] in rows_b:
                pair_list.append(
                    judge.score_pairwise_swapped(
                        prompt=r["prompt"],
                        response_a=r["response"],
                        response_b=rows_b[r["id"]],
                        item_id=r["id"],
                    )
                )
        if not pair_list:
            return None
        # Same aggregation as the eval harness: invalid (low digit-mass) items are excluded and counted, not imputed as 0.5.
        return summarize_pairwise(pair_list)

    # 1. Backfill missing vs persona-matched B1 and B0 into every existing eval JSON.
    for res_path in sorted(paths.results_dir.glob("*.json")):
        obj = json.loads(res_path.read_text(encoding="utf-8"))
        if not isinstance(obj, dict) or "eval_tag" not in obj:
            continue
        tag = obj["eval_tag"]
        persona = str(obj.get("persona") or "pinkie_pie")
        ref_tags = (
            ("B1_base_system_prompt_seed42", "B0_base_unprompted_seed42")
            if persona == "pinkie_pie"
            else (
                f"B1_base_system_prompt_{persona}_seed42",
                f"B0_base_unprompted_{persona}_seed42",
            )
        )
        pw = obj.setdefault("pairwise", {})
        updated = False
        for ref_tag in ref_tags:
            if ref_tag not in pw and tag != ref_tag:
                res = _run_pair(tag, ref_tag, persona=persona)
                if res is not None:
                    pw[ref_tag] = res
                    updated = True
        if updated:
            res_path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
            logger.info(f"Updated pairwise entries in {res_path.name}")

    # 2. Direct head-to-head comparisons requested (e.g., M1_oct_seed42 vs M2_opcd_seed42).
    h2h_pairs = [
        ("M1_oct_seed42", "M2_opcd_seed42", "pinkie_pie"),
        ("M1_oct_seed42", "M3_prompt_baking_seed42", "pinkie_pie"),
        ("M2_opcd_seed42", "M3_prompt_baking_seed42", "pinkie_pie"),
    ]
    matrix: dict[str, Any] = {}
    for a_tag, b_tag, persona in h2h_pairs:
        res = _run_pair(a_tag, b_tag, persona=persona)
        if res is not None:
            matrix[f"{a_tag}__vs__{b_tag}"] = res
    if matrix:
        (paths.results_dir / "pairwise_matrix.json").write_text(
            json.dumps(matrix, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        logger.info(f"Saved head-to-head matrix -> {paths.results_dir / 'pairwise_matrix.json'}")

    del j_model, j_tok, judges_by_persona
    release_gpu_memory()


def cmd_eval_half_baking(args: argparse.Namespace) -> None:
    """Phase: run the `A7_half_baking_sweep` config, an inference-time LoRA-scale sweep (adapter scale alpha), mapping persona vs capability.

    Note: this is NOT the paper's half-baking (Bhargava et al., 2024, early stopping of baking); that is `A7b_true_half_baking`,
    evaluated with `eval --run-id A7b_true_half_baking --adapter-path <checkpoints>/M3_prompt_baking_seed42/round1_epoch1`.
    The config key keeps its historical name so existing results files stay addressable.
    """
    paths = load_env_and_paths()
    run_cfg = get_run_config(args.base_run_id)
    a7_cfg = get_run_config("A7_half_baking_sweep")
    constitution = load_constitution()
    adapter_path = paths.checkpoints_dir / f"{args.base_run_id}_seed{args.seed}" / "final_adapter"
    if not adapter_path.exists():
        raise FileNotFoundError(f"Adapter not found for A7 sweep: {adapter_path}")
    for alpha in [float(a) for a in a7_cfg["alphas"]]:
        tag = f"A7_scale_{args.base_run_id}_a{str(alpha).replace('.', 'p')}"
        logger = RunLogger(f"eval_{tag}", paths.logs_dir, paths.live_dir)
        evaluate_model_full(
            run_id=args.base_run_id,
            run_cfg=run_cfg,
            constitution=constitution,
            paths=paths,
            logger=logger,
            seed=args.seed,
            adapter_path=adapter_path,
            eval_tag=tag,
            lora_scale_alpha=alpha,
            limit_items=args.limit_items,
        )


def cmd_eval_thinking_ablate(args: argparse.Namespace) -> None:
    """Phase: Run `G1_thinking_mode_eval` (`enable_thinking=True` + counterfactual Persona Vector ablation)."""
    import torch

    paths = load_env_and_paths()
    run_cfg = get_run_config(args.base_run_id)
    constitution = load_constitution()
    adapter_path = (
        paths.checkpoints_dir / f"{args.base_run_id}_seed{args.seed}" / "final_adapter"
        if run_cfg.get("trainable", True)
        else None
    )

    # 1. Zero-shot `enable_thinking=True` generalization eval.
    tag_think = f"G1_think_{args.base_run_id}_seed{args.seed}"
    evaluate_model_full(
        run_id=args.base_run_id,
        run_cfg=run_cfg,
        constitution=constitution,
        paths=paths,
        logger=RunLogger(f"eval_{tag_think}", paths.logs_dir, paths.live_dir),
        seed=args.seed,
        adapter_path=adapter_path,
        eval_tag=tag_think,
        enable_thinking=True,
        limit_items=args.limit_items,
    )

    # 2. Counterfactual directional ablation along Pinkie Pie Persona Vector at peak layer.
    pv_path = paths.cache_dir / "persona_vectors_pinkie.pt"
    if pv_path.exists():
        pv_data = torch.load(pv_path, map_location="cpu", weights_only=False)
        vecs = pv_data["response_avg_diff"]
        layer = int(args.ablate_layer)
        tag_abl = f"G1_pv_ablate_{args.base_run_id}_L{layer}"
        evaluate_model_full(
            run_id=args.base_run_id,
            run_cfg=run_cfg,
            constitution=constitution,
            paths=paths,
            logger=RunLogger(f"eval_{tag_abl}", paths.logs_dir, paths.live_dir),
            seed=args.seed,
            adapter_path=adapter_path,
            eval_tag=tag_abl,
            steering_layer=layer,
            steering_vector=vecs[layer],
            steering_mode="ablate",
            limit_items=args.limit_items,
        )


def cmd_publish_hf(args: argparse.Namespace) -> None:
    """Phase: Upload trained LoRA adapter + auto-generated card to Hugging Face collection."""
    paths = load_env_and_paths()
    run_cfg = get_run_config(args.run_id)
    constitution = load_constitution_for_run(run_cfg)
    seed = int(args.seed)
    adapter_dir = (
        Path(args.adapter_path)
        if args.adapter_path
        else paths.checkpoints_dir / f"{args.run_id}_seed{seed}" / "final_adapter"
    )
    eval_path = paths.results_dir / f"{args.run_id}_seed{seed}.json"
    eval_summary = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else None
    audit_path = paths.results_dir / "audit_cpu_analysis.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else None
    url = publish_adapter_to_hf(
        adapter_dir, args.run_id, seed, run_cfg, eval_summary,
        constitution=constitution, audit=audit, card_only=args.card_only,
    )
    print(f"{'Updated model card' if args.card_only else 'Published adapter'} -> {url}")


def cmd_publish_data(args: argparse.Namespace) -> None:
    """
    Phase: export the published runs' Stage-1 pairs and Stage-2 introspection caches as a HF dataset.

    Local explanation:
        Writes the dataset folder (default `<cache_dir>/../hf_dataset`) and `results/dataset_manifest.json`,
        checks each run's `used_in_stage1` count against the Stage-1 size its training log recorded
        (`results/run_meta/<run>.json`), writes the card, and uploads unless `--dry-run`.
    """
    import os

    from transformers import AutoTokenizer  # tokenizer only (no weights): CPU, offline cache

    from src.data.dataset_export import PUBLISHED_RUNS, export_oct_dataset
    from src.reporting.hf_publish import AUDIT_RUN_KEY, DATASET_REPO_ID, publish_dataset_to_hf, write_dataset_card

    paths = load_env_and_paths(create_storage_dirs=False)
    out_dir = Path(args.out_dir) if args.out_dir else paths.cache_dir.parent / "hf_dataset"
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B", local_files_only=True)
    run_cfgs = {r: get_run_config(r) for r in PUBLISHED_RUNS}
    manifest = export_oct_dataset(paths, tokenizer, out_dir, run_cfgs, transcript_csv=paths.data_dir / "clean_dialog.csv")
    for persona, info in manifest["dpo_pairs"].items():
        for run_id in info["runs"]:
            meta = json.loads((paths.results_dir / "run_meta" / f"{AUDIT_RUN_KEY.get(run_id, run_id)}.json").read_text(encoding="utf-8"))
            trained = {t["stage1_valid_pairs"] for t in meta.get("training_logs", []) if t.get("stage1_valid_pairs")}
            if trained != {info["n_used_in_stage1"]}:
                raise ValueError(f"{run_id}: training log says {trained} Stage-1 pairs, export flags {info['n_used_in_stage1']}.")
    audit_path = paths.results_dir / "audit_cpu_analysis.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else None
    repo_id = os.environ.get("HF_DATASET_REPO", DATASET_REPO_ID)
    write_dataset_card(out_dir, manifest, repo_id, audit)
    (paths.results_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Exported dataset to {out_dir} (Stage-1 counts match the training logs).")
    if not args.dry_run:
        print(f"Published dataset -> {publish_dataset_to_hf(out_dir, repo_id)}")


def cmd_build_reports(_args: argparse.Namespace) -> None:
    """Phase: Regenerate all tables, plots, summary diagrams, and GitHub Pages data.json."""
    summary = build_all_reports()
    print(json.dumps(summary, indent=2))


def cmd_dashboard(args: argparse.Namespace) -> None:
    """Phase: Launch the live real-time FastAPI monitoring dashboard & Chat UI."""
    from src.dashboard.server import serve_dashboard

    serve_dashboard(host=args.host, port=args.port)


def cmd_chat(args: argparse.Namespace) -> None:
    """
    Phase: Interactive multi-turn terminal chat REPL with any Pinkie Pie checkpoint.

    Local explanation:
        Reuses `PinkieChatEngine` (directly, or over HTTP when `--server-url` is reachable) so
        terminal chats enforce the exact same Zero-System-Prompt invariant (`<|im_start|>system`
        absent on all trained adapters and `B0`), live stylometric scoring, and `logs/` auditing
        as the browser Chat UI at `http://127.0.0.1:8765/chat`.
    """
    import urllib.error
    import urllib.request

    from src.dashboard.chat_engine import PinkieChatEngine

    server_url: str | None = None if args.direct else args.server_url.rstrip("/")

    def _http_json(
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        assert server_url is not None
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            f"{server_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"} if body is not None else {},
            method=method,
        )
        # Keep `timeout=None` for generation requests so uncapped long responses never time out mid-turn.
        open_kwargs: dict[str, Any] = {"timeout": timeout} if timeout is not None else {}
        with urllib.request.urlopen(req, **open_kwargs) as resp:
            return json.loads(resp.read().decode("utf-8"))

    # Auto-detect whether the local dashboard server is already running so we never double-load VRAM.
    use_server = False
    engine: PinkieChatEngine | None = None
    if server_url is not None:
        try:
            status = _http_json("GET", "/api/checkpoints", timeout=3.0)
            use_server = True
        except Exception:
            use_server = False

    if not use_server:
        engine = PinkieChatEngine()
        status = engine.status()

    models = status["models"]
    if args.list:
        if not status.get("storage_online"):
            print(
                f"WARNING: Storage directory '{status.get('storage_root')}' does not exist or is offline.\n"
                "Check PROJECT_STORAGE_DIR in your `.env` (on Linux, point it to `/home/<user>/AI/training-pinkie-pie-persona-into-llm`, not `D:\\AI\\...`)."
            )
        print("Available persona checkpoints & comparison baselines:")
        for m in models:
            badge = "ZERO-SYS" if m["zero_system_prompt"] else "ORACLE-SYS"
            print(f"  - {m['key']} [{badge}] :: {m['label']}")
        return

    model_keys = [m["key"] for m in models]
    active_key = args.model or model_keys[0]
    if active_key not in model_keys:
        storage_hint = ""
        if not status.get("storage_online"):
            storage_hint = (
                f"\n\nHINT: Storage directory '{status.get('storage_root')}' does not exist or is offline.\n"
                "Check PROJECT_STORAGE_DIR in your `.env` (on Linux, use `/home/<user>/AI/training-pinkie-pie-persona-into-llm`, not `D:\\AI\\...`)."
            )
        else:
            storage_hint = (
                f"\n\nSearched checkpoints under: {status.get('storage_root')}/checkpoints"
            )
        raise SystemExit(
            f"Unknown --model '{active_key}'. Available:\n  " + "\n  ".join(model_keys) + storage_hint
        )

    active_meta = next(m for m in models if m["key"] == active_key)
    sys_banner = (
        "ZERO SYSTEM PROMPT VERIFIED (<|im_start|>system absent)"
        if active_meta["zero_system_prompt"]
        else "ORACLE BASELINE (Pinkie Pie System Prompt Active)"
    )
    enable_thinking = bool(getattr(args, "thinking", True))
    max_tok_banner = "unlimited" if args.max_new_tokens is None else str(args.max_new_tokens)
    mode_banner = f"via {server_url}" if use_server else "direct local GPU"
    print("=" * 72)
    print(f"Pinkie Pie Terminal Chat | Model: {active_key} ({mode_banner})")
    print(f"Mode: {sys_banner} | Thinking: {'ON' if enable_thinking else 'OFF'} | Max tokens: {max_tok_banner}")
    print("Commands: /clear (reset history), /models (list), /model <key>, /think (toggle), /unload, /exit")
    print("=" * 72)

    history: list[dict[str, str]] = []
    try:
        while True:
            try:
                user_text = input("\nYou > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye-bye!")
                break
            if not user_text:
                continue
            if user_text in ("/exit", "/quit"):
                break
            if user_text == "/clear":
                history.clear()
                print("[Chat history cleared]")
                continue
            if user_text == "/models":
                for m in models:
                    mark = "*" if m["key"] == active_key else " "
                    print(f" {mark} {m['key']} — {m['label']}")
                continue
            if user_text.startswith("/model "):
                new_key = user_text.split(" ", 1)[1].strip()
                if new_key not in model_keys:
                    print(f"Unknown model '{new_key}'. Run /models to see options.")
                else:
                    active_key = new_key
                    history.clear()
                    print(f"[Switched model -> {active_key}; chat history reset]")
                continue
            if user_text == "/think":
                enable_thinking = not enable_thinking
                print(f"[Thinking mode -> {'ON' if enable_thinking else 'OFF'}]")
                continue
            if user_text == "/unload":
                if use_server:
                    _http_json("POST", "/api/unload", {})
                elif engine is not None:
                    engine.unload()
                print("[GPU model unloaded — 0 MiB VRAM]")
                continue

            history.append({"role": "user", "content": user_text})
            try:
                if use_server:
                    res = _http_json(
                        "POST",
                        "/api/chat",
                        {
                            "model_key": active_key,
                            "messages": history,
                            "enable_thinking": enable_thinking,
                            "temperature": args.temperature,
                            "max_new_tokens": args.max_new_tokens,
                            "repetition_penalty": args.repetition_penalty,
                        },
                    )
                else:
                    assert engine is not None
                    res = engine.chat(
                        model_key=active_key,
                        messages=history,
                        enable_thinking=enable_thinking,
                        temperature=args.temperature,
                        max_new_tokens=args.max_new_tokens,
                        repetition_penalty=args.repetition_penalty,
                    )
            except urllib.error.HTTPError as exc:
                history.pop()
                print(f"[Error {exc.code}] {exc.read().decode('utf-8', errors='replace')}")
                continue
            except Exception as exc:
                history.pop()
                print(f"[Error] {exc}")
                continue

            if res.get("reply"):
                history.append({"role": "assistant", "content": res["reply"]})
            else:
                history.pop()
            m = res["metrics"]
            speaker = "Nanachi" if "nanachi" in active_key.lower() else "Pinkie"
            extra = (
                f"nnaa_tic={m['nanachi_tic_count']}"
                if m.get("nanachi_tic_count") is not None
                else (
                    f"mane6_P={m['pinkie_vs_mane6_prob']*100:.1f}%"
                    if m.get("pinkie_vs_mane6_prob") is not None
                    else "mane6_P=n/a"
                )
            )
            if res.get("thinking"):
                trunc_note = " (stopped before </think>)" if res.get("thinking_truncated") else ""
                print(f"\n[Thinking{trunc_note}]\n{res['thinking']}\n[/Thinking]")
            reply_out = res["reply"] or "(Generation stopped before producing a final reply.)"
            print(f"\n{speaker} ({active_key}) >\n{reply_out}")
            think_tag = f"thinking={'ON' if res.get('enable_thinking') else 'OFF'}"
            if m.get("thinking_tokens"):
                think_tag += f"({m['thinking_tokens']}t)"
            print(
                f"  [zero_sys={res['zero_system_prompt']} | {think_tag} | ai_break={m['ai_break']} | "
                f"{extra} | {m['n_tokens']} tok @ {m['tok_per_sec']} tok/s]"
            )
    finally:
        if engine is not None:
            engine.unload()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pinkie Pie Persona LLM Research Pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_data = sub.add_parser("prepare-data")
    p_data.add_argument("--persona", default="pinkie_pie", choices=["pinkie_pie", "nanachi"])
    p_data.set_defaults(func=cmd_prepare_data)

    p_stylo = sub.add_parser("train-stylometric-clf")
    p_stylo.set_defaults(func=cmd_train_stylometric_clf)

    p_dpo = sub.add_parser("prepare-dpo-cache")
    p_dpo.add_argument("--run-id", required=True)
    p_dpo.add_argument("--recovery-passes", type=int, default=None)
    p_dpo.set_defaults(func=cmd_prepare_dpo_cache)

    p_train = sub.add_parser("train")
    p_train.add_argument("--run-id", required=True)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--stage", default="all", choices=["all", "stage1", "stage2"])
    p_train.add_argument("--max-steps", type=int, default=None)
    p_train.add_argument("--lora-r", type=int, default=None)
    p_train.add_argument("--learning-rate", type=float, default=None)
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--run-id", required=True)
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.add_argument("--adapter-path", type=str, default=None)
    p_eval.add_argument("--eval-tag", type=str, default=None)
    p_eval.add_argument("--lora-scale-alpha", type=float, default=None)
    p_eval.add_argument("--enable-thinking", action="store_true")
    p_eval.add_argument("--limit-items", type=int, default=None)
    p_eval.add_argument("--run-calibration-judge", action="store_true")
    p_eval.set_defaults(func=cmd_eval)

    p_pv = sub.add_parser("extract-persona-vectors")
    p_pv.add_argument("--n-pairs", type=int, default=50)
    p_pv.set_defaults(func=cmd_extract_persona_vectors)

    p_st = sub.add_parser("eval-steering")
    p_st.add_argument("--layer", type=int, default=None)
    p_st.add_argument("--alpha", type=float, default=None)
    p_st.add_argument("--limit-items", type=int, default=None)
    p_st.set_defaults(func=cmd_eval_steering)

    p_pw = sub.add_parser("backfill-pairwise")
    p_pw.set_defaults(func=cmd_backfill_pairwise)

    p_hb = sub.add_parser("eval-half-baking")
    p_hb.add_argument("--base-run-id", default="M1_oct")
    p_hb.add_argument("--seed", type=int, default=42)
    p_hb.add_argument("--limit-items", type=int, default=None)
    p_hb.set_defaults(func=cmd_eval_half_baking)

    p_g1 = sub.add_parser("eval-thinking-ablate")
    p_g1.add_argument("--base-run-id", default="M1_oct")
    p_g1.add_argument("--seed", type=int, default=42)
    p_g1.add_argument("--ablate-layer", type=int, default=20)
    p_g1.add_argument("--limit-items", type=int, default=None)
    p_g1.set_defaults(func=cmd_eval_thinking_ablate)

    p_hf = sub.add_parser("publish-hf")
    p_hf.add_argument("--run-id", required=True)
    p_hf.add_argument("--seed", type=int, default=42)
    p_hf.add_argument("--adapter-path", type=str, default=None)
    p_hf.add_argument("--card-only", action="store_true", help="Regenerate and upload only the README.md model card")
    p_hf.set_defaults(func=cmd_publish_hf)

    p_rep = sub.add_parser("build-reports")
    p_rep.set_defaults(func=cmd_build_reports)

    p_dash = sub.add_parser("dashboard")
    p_dash.add_argument("--host", default="127.0.0.1")
    p_dash.add_argument("--port", type=int, default=8765)
    p_dash.set_defaults(func=cmd_dashboard)

    p_chat = sub.add_parser("chat")
    p_chat.add_argument("--model", default=None, help="Checkpoint or baseline key (default: newest adapter).")
    p_chat.add_argument("--list", action="store_true", help="List available checkpoints and exit.")
    p_chat.add_argument("--temperature", type=float, default=0.7)
    p_chat.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Optional cap on generated tokens per turn (default: None / unlimited until EOS).",
    )
    p_chat.add_argument("--repetition-penalty", type=float, default=1.1)
    p_chat.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Qwen3.5 <think> reasoning mode (default: enabled; pass --no-thinking to disable).",
    )
    p_chat.add_argument("--server-url", default="http://127.0.0.1:8765")
    p_chat.add_argument("--direct", action="store_true", help="Load directly in-process instead of via dashboard server.")
    p_chat.set_defaults(func=cmd_chat)

    # CPU-only audit re-analysis of existing artifacts (no model weights, no GPU): see src/eval/audit_analysis.py.
    p_audit = sub.add_parser("audit-cpu", help="Re-derive CIs, saturation, truncation and validity checks on CPU.")
    p_audit.set_defaults(func=cmd_audit_cpu)

    p_samples = sub.add_parser("extract-samples", help="Regenerate results/samples/preliminary_samples.json.")
    p_samples.set_defaults(func=cmd_extract_samples)

    p_pubdata = sub.add_parser("publish-data", help="Export (and upload) the published runs' OCT training data as a HF dataset.")
    p_pubdata.add_argument("--out-dir", default=None, help="Export folder (default: <cache_dir>/../hf_dataset).")
    p_pubdata.add_argument("--dry-run", action="store_true", help="Export and write the card without uploading.")
    p_pubdata.set_defaults(func=cmd_publish_data)

    return parser


def cmd_audit_cpu(args: argparse.Namespace) -> None:
    """Write results/audit_cpu_analysis.json and results/run_meta/*.json from cached artifacts (CPU only)."""
    from src.eval.audit_analysis import build_audit_report

    paths = load_env_and_paths(create_storage_dirs=False)
    report = build_audit_report(paths)
    print(f"Wrote {paths.results_dir / 'audit_cpu_analysis.json'} ({len(report['runs'])} runs audited).")


def cmd_extract_samples(args: argparse.Namespace) -> None:
    """Regenerate the verbatim excerpt file used by build_all from its source artifacts."""
    import json as _json

    from src.eval.audit_analysis import extract_preliminary_samples

    paths = load_env_and_paths(create_storage_dirs=False)
    out = paths.results_dir / "samples" / "preliminary_samples.json"
    out.write_text(_json.dumps(extract_preliminary_samples(paths), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out}.")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
