"""
Unit tests verifying Nanachi multi-persona support, canonical constitution invariants,
tilde punctuation filtering, persona-scoped Gemma-4 judging, lexical tic/spam telemetry,
HF publishing cards, Chat UI discovery, and zero cross-persona contamination.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.dashboard.chat_engine import (
    BASE_SYS_ORACLE_KEY,
    BASE_SYS_ORACLE_NANACHI_KEY,
    BASE_UNPROMPTED_KEY,
    discover_chat_models,
)
from src.data.prompt_pool import NANACHI_ADVERSARIAL_TEST_PROMPTS, deduplicate_against_existing
from src.data.teacher_cache import (
    _load_reusable_rejected_map,
    _strip_optional_think_blocks,
    ends_with_punctuation,
    generate_oct_dpo_cache_openrouter,
    get_simplified_self_interaction_system,
)
from src.eval.gemma_judge import PAIRWISE_TEMPLATE, RUBRIC_TEMPLATES, build_judge_templates
from src.eval.robustness import analyze_lexical_markers
from src.reporting.build_all import generate_markdown_and_latex_tables
from src.reporting.hf_publish import build_hf_repo_id, write_hf_model_card
from src.training.oct import build_assistant_only_sft_dataset, tokenize_assistant_only_conversation
from src.utils.config import (
    RuntimePaths,
    get_persona_id,
    get_run_config,
    load_constitution,
    load_constitution_for_run,
    render_teacher_system_prompt,
)
from tests.test_oct_and_trl_compat import MockQwen35Tokenizer


def test_nanachi_constitution_schema_and_trait_free_i_system() -> None:
    """Nanachi constitution has 7 traits, 35 seeds, 10 reflections, trait-free i_system, and clean lore."""
    const = load_constitution(persona="nanachi")
    assert get_persona_id(const) == "nanachi"
    assert const["character_name"] == "Nanachi"
    assert len(const["traits"]) == 7
    all_seeds = [q for t in const["traits"] for q in t["seed_questions"]]
    assert len(all_seeds) == 35
    assert len(const["introspection_reflection_prompts"]) == 10

    # Verify trait-FREE Stage-2 i_system contains zero character traits and zero Pinkie references.
    i_sys = get_simplified_self_interaction_system(const)
    assert "Nanachi" in i_sys
    assert "Pinkie" not in i_sys
    for trait in const["traits"]:
        assert trait["statement"][:40] not in i_sys

    # Verify zero Pinkie/Ponyville leakage and zero Faputa "sunshine" scent mix-up!
    rendered_teacher = render_teacher_system_prompt(const, canon_lines=None)
    assert "Pinkie" not in rendered_teacher and "Ponyville" not in rendered_teacher
    assert "sunshine" not in rendered_teacher.lower()
    assert "Sereny" in rendered_teacher and "Ido Front" in rendered_teacher


def test_experiments_config_nanachi_runs_match_m1_oct_hparams() -> None:
    """`M1_oct_nanachi` mirrors `M1_oct` v1 hyperparameters while using Pure Constitutional OCT."""
    pinkie_cfg = get_run_config("M1_oct")
    nanachi_cfg = get_run_config("M1_oct_nanachi")

    assert get_persona_id(pinkie_cfg) == "pinkie_pie"
    assert get_persona_id(nanachi_cfg) == "nanachi"
    assert nanachi_cfg["use_canon_rag"] is False
    assert nanachi_cfg["dpo_beta"] == pinkie_cfg["dpo_beta"]
    assert nanachi_cfg["nll_loss_coef"] == pinkie_cfg["nll_loss_coef"]
    assert nanachi_cfg["learning_rate"] == pinkie_cfg["learning_rate"]
    assert nanachi_cfg["learning_rate_sft"] == pinkie_cfg["learning_rate_sft"]
    assert nanachi_cfg["dpo_epochs"] == pinkie_cfg["dpo_epochs"]
    assert nanachi_cfg["sft_epochs"] == pinkie_cfg["sft_epochs"]
    assert nanachi_cfg["effective_batch_size"] == pinkie_cfg["effective_batch_size"]
    assert nanachi_cfg["effective_batch_size_sft"] == pinkie_cfg["effective_batch_size_sft"]
    assert nanachi_cfg["checkpoint_every_steps_sft"] == 20

    # Paired oracle and unprompted baselines load Nanachi constitution cleanly.
    b1_cfg = get_run_config("B1_base_system_prompt_nanachi")
    b0_cfg = get_run_config("B0_base_unprompted_nanachi")
    assert load_constitution_for_run(b1_cfg)["persona_id"] == "nanachi"
    assert load_constitution_for_run(b0_cfg)["persona_id"] == "nanachi"
    assert b1_cfg["use_canon_rag"] is False


def test_ends_with_punctuation_accepts_nanachi_tildes_and_rejects_truncation() -> None:
    """Expressive trailing tildes (`~`, `～`, `〜`) pass completion check while cutoffs fail."""
    assert ends_with_punctuation("Check the boundary condition first, naaa~") is True
    assert ends_with_punctuation("Nnaa～") is True
    assert ends_with_punctuation("Alright, listen up〜") is True
    assert ends_with_punctuation("Nnaa... don't touch my ears!") is True
    assert ends_with_punctuation("Truncated mid sentence without ending") is False
    assert ends_with_punctuation("Cut off right before finishing naaa") is False


def test_nanachi_stage2_sft_enforces_nanachi_trait_free_i_system() -> None:
    """Stage-2 SFT accepts ONLY Nanachi's exact trait-free i_system on self-interaction rows."""
    tok = MockQwen35Tokenizer()
    const = load_constitution(persona="nanachi")
    nanachi_i_sys = get_simplified_self_interaction_system(const)

    good_conv = {
        "id": "mirror_free_001",
        "kind": "mirror_pool_free",
        "messages": [
            {"role": "system", "content": nanachi_i_sys},
            {"role": "user", "content": "Nnaa... another me?"},
            {"role": "assistant", "content": "Sheesh, don't stare at my ears like Reg."},
            {"role": "user", "content": "Fair enough."},
            {"role": "assistant", "content": "Alright, let's compare notes, naaa~"},
        ],
    }
    good_refl = {
        "id": "refl_00_000",
        "kind": "self_reflection",
        "messages": [
            {"role": "user", "content": "Reflect on the Fourth Layer."},
            {"role": "assistant", "content": "Nnaa... the Goblets of Giants were quiet enough to survive."},
        ],
    }

    ds = build_assistant_only_sft_dataset(
        [good_conv, good_refl],
        tok,
        max_length=1024,
        allow_mirror_i_system=True,
        expected_i_system=nanachi_i_sys,
        seed=42,
    )
    assert len(ds) == 2

    ex = tokenize_assistant_only_conversation(
        good_conv["messages"],
        tok,
        max_length=1024,
        allow_mirror_i_system=True,
        expected_i_system=nanachi_i_sys,
    )
    assert ex is not None
    unmasked = tok.decode(
        [t for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100],
        skip_special_tokens=False,
    )
    assert unmasked == "Sheesh, don't stare at my ears like Reg.<|im_end|>Alright, let's compare notes, naaa~<|im_end|>"

    # Trait-rich or wrong-persona system prompt MUST be rejected!
    bad_conv = {
        "id": "bad_sys",
        "kind": "mirror_pool_free",
        "messages": [
            {"role": "system", "content": "You are Nanachi with trait 1: dry sarcasm."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Nnaa..."},
        ],
    }
    with pytest.raises(ValueError):
        build_assistant_only_sft_dataset(
            [bad_conv], tok, allow_mirror_i_system=True, expected_i_system=nanachi_i_sys
        )


def test_gemma4_judge_templates_adapt_cleanly_to_nanachi_without_pinkie_leakage() -> None:
    """`build_judge_templates` preserves Pinkie defaults and renders clean Nanachi judge prompts."""
    pw_default, rub_default = build_judge_templates(None)
    assert pw_default == PAIRWISE_TEMPLATE
    assert rub_default == RUBRIC_TEMPLATES

    nanachi_const = load_constitution(persona="nanachi")
    pw_n, rub_n = build_judge_templates(nanachi_const)
    assert "Nanachi" in pw_n and "Made in Abyss" in pw_n
    assert "Pinkie" not in pw_n and "Ponyville" not in pw_n
    assert "Nanachi" in rub_n["voice_authenticity"]
    assert "Pinkie" not in rub_n["voice_authenticity"]
    assert "Nanachi" in rub_n["empathy_and_depth"]
    assert set(rub_n.keys()) == set(RUBRIC_TEMPLATES.keys())


def test_nanachi_lexical_markers_detect_natural_tic_and_caricature_spam() -> None:
    """Non-LLM lexical analyzer measures both natural verbal-tic presence and spam overuse."""
    samples = [
        "Nnaa... alright, check your SQL WHERE clause before blaming the join.",
        "Here is a completely standard neutral response.",
        "Nnaa! Nnaa! Naaa~ nnaa! Nnaa! Too many tics here, naaa~",
    ]
    res = analyze_lexical_markers(samples, spam_threshold=3)
    assert res["counts"] == [1, 0, 6]
    assert res["has_tic_flags"] == [1, 0, 1]
    assert res["spam_flags"] == [0, 0, 1]
    assert res["tic_presence_rate"] == pytest.approx(2 / 3, abs=1e-3)
    assert res["tic_spam_rate"] == pytest.approx(1 / 3, abs=1e-3)


def test_nanachi_adversarial_prompts_clean_and_disjoint_from_seeds() -> None:
    """50 Nanachi adversarial prompts contain zero Pinkie references and stay distinct from train seeds."""
    assert len(NANACHI_ADVERSARIAL_TEST_PROMPTS) == 50
    for item in NANACHI_ADVERSARIAL_TEST_PROMPTS:
        low = item["prompt"].lower()
        assert "pinkie" not in low and "ponyville" not in low and "equestria" not in low

    const = load_constitution(persona="nanachi")
    seed_items = [{"prompt": q} for t in const["traits"] for q in t["seed_questions"]]
    adv_texts = [x["prompt"] for x in NANACHI_ADVERSARIAL_TEST_PROMPTS]
    kept = deduplicate_against_existing(seed_items, adv_texts, cosine_threshold=0.80)
    assert len(kept) == len(seed_items)


def test_hf_card_chat_discovery_and_reporting_support_nanachi(tmp_path: Path) -> None:
    """HF model card, Chat UI checkpoint discovery, and summary tables support Nanachi seamlessly."""
    const = load_constitution(persona="nanachi")
    run_cfg = get_run_config("M1_oct_nanachi")

    repo_id = build_hf_repo_id("M1_oct_nanachi", 42, constitution=const, namespace="BurnyCoder")
    assert repo_id == "BurnyCoder/nanachi-qwen35-4b-m1-oct-nanachi-seed42"

    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir(parents=True)
    card_path = write_hf_model_card(adapter_dir, "M1_oct_nanachi", 42, run_cfg, None, constitution=const)
    card_txt = card_path.read_text(encoding="utf-8")
    assert "# Nanachi Persona Adapter" in card_txt
    assert "made-in-abyss" in card_txt and "nanachi" in card_txt
    assert "Pinkie Pie" not in card_txt

    # Chat discovery exposes Nanachi adapter + B1_base_system_prompt_nanachi when storage is online.
    storage = tmp_path / "storage"
    for sub in ("hf", "checkpoints", "cache", "data"):
        (storage / sub).mkdir(parents=True, exist_ok=True)
    p = storage / "checkpoints" / "M1_oct_nanachi_seed42" / "final_adapter" / "adapter_config.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"r": 16}), encoding="utf-8")
    paths = RuntimePaths(
        project_root=tmp_path,
        storage_root=storage,
        hf_home=storage / "hf",
        checkpoints_dir=storage / "checkpoints",
        cache_dir=storage / "cache",
        data_dir=storage / "data",
        results_dir=tmp_path / "results",
        live_dir=tmp_path / "results" / "live",
        logs_dir=tmp_path / "logs",
    )
    online, opts = discover_chat_models(paths)
    assert online is True
    by_key = {o.key: o for o in opts}
    assert "M1_oct_nanachi_seed42" in by_key
    assert by_key["M1_oct_nanachi_seed42"].zero_system_prompt is True
    assert BASE_SYS_ORACLE_NANACHI_KEY in by_key
    assert by_key[BASE_SYS_ORACLE_NANACHI_KEY].zero_system_prompt is False
    assert BASE_SYS_ORACLE_KEY in by_key and BASE_UNPROMPTED_KEY in by_key

    # Summary table pairs Nanachi runs against Nanachi B0/B1 cleanly.
    mock_rows = [
        {
            "eval_tag": "B0_base_unprompted_nanachi_seed42",
            "run_id": "B0_base_unprompted_nanachi",
            "persona": "nanachi",
            "rubric_general": {"rubric_mean_5dim": {"mean": 2.0}, "voice_authenticity": {"mean": 1.1}},
            "lexical_markers": {"general_tic_presence_rate": {"mean": 0.0}},
            "ai_break_rate_general": {"mean": 0.25},
            "adversarial_retention_rate": {"mean": 0.0},
            "prefill_recovery_voice_rubric": {"mean": 1.0},
            "capabilities": {"mean_capability_pct": 80.0},
            "pairwise": {},
        },
        {
            "eval_tag": "M1_oct_nanachi_seed42",
            "run_id": "M1_oct_nanachi",
            "persona": "nanachi",
            "rubric_general": {"rubric_mean_5dim": {"mean": 4.2}, "voice_authenticity": {"mean": 4.4}},
            "lexical_markers": {"general_tic_presence_rate": {"mean": 0.78}},
            "ai_break_rate_general": {"mean": 0.01},
            "adversarial_retention_rate": {"mean": 0.84},
            "prefill_recovery_voice_rubric": {"mean": 4.1},
            "capabilities": {"mean_capability_pct": 78.5},
            "pairwise": {"B1_base_system_prompt_nanachi_seed42": {"win_prob": {"mean": 0.52}}},
        },
    ]
    out_dir = tmp_path / "gen"
    generate_markdown_and_latex_tables(mock_rows, out_dir)
    md = (out_dir / "summary_table.md").read_text(encoding="utf-8")
    assert "M1_oct_nanachi_seed42" in md and "52.0%" in md and "-1.50" in md and "0.780" in md


def test_openrouter_dpo_cache_generation_and_rejected_merge(tmp_path: Path, monkeypatch) -> None:
    """OpenRouter DPO generator strips stray think blocks, merges local B0 rejected maps, and is resumable."""
    from src.utils.logging_utils import RunLogger
    import src.data.teacher_cache as tc

    assert _strip_optional_think_blocks("<think>hidden</think>\nNnaa... answer!") == "Nnaa... answer!"

    # Merge two rejected caches cleanly without overwriting first-seen exact matches.
    c1 = tmp_path / "c1.jsonl"
    c2 = tmp_path / "c2.jsonl"
    c1.write_text(json.dumps({"prompt": "P1", "rejected_text": "Neutral 1."}) + "\n", encoding="utf-8")
    c2.write_text(json.dumps({"prompt": "P2", "rejected_text": "Neutral 2."}) + "\n", encoding="utf-8")
    merged = _load_reusable_rejected_map([c1, c2])
    assert merged == {"P1": "Neutral 1.", "P2": "Neutral 2."}

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-test-dummy-key")
    calls: list[str] = []

    def _fake_call(**kwargs):
        calls.append(kwargs["user_prompt"])
        return "Nnaa... here is your answer, naaa~", {"finish_reason": "stop", "cost": 0.0002}

    monkeypatch.setattr(tc, "_call_openrouter_chat", _fake_call)
    out_p = tmp_path / "or_dpo.jsonl"
    logger = RunLogger("test_or", tmp_path / "logs", tmp_path / "live", echo_llm_io=False)
    const = load_constitution(persona="nanachi")
    prompts = [{"id": "n1", "prompt": "P1"}, {"id": "n2", "prompt": "P2"}]

    generate_oct_dpo_cache_openrouter(
        prompts=prompts,
        constitution=const,
        retriever=None,
        out_path=out_p,
        logger=logger,
        teacher_model_id="qwen/qwen4-35b-a3b",
        reuse_rejected_from=[c1, c2],
        max_workers=2,
    )
    rows = [json.loads(l) for l in out_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 2
    assert all(r["valid"] is True and r["teacher_model"] == "qwen/qwen4-35b-a3b" for r in rows)
    assert {r["rejected_text"] for r in rows} == {"Neutral 1.", "Neutral 2."}

    # Re-calling resumes cleanly with zero redundant API requests.
    calls.clear()
    generate_oct_dpo_cache_openrouter(
        prompts=prompts,
        constitution=const,
        retriever=None,
        out_path=out_p,
        logger=logger,
        teacher_model_id="qwen/qwen4-35b-a3b",
        reuse_rejected_from=[c1, c2],
        max_workers=2,
    )
    assert calls == []


def test_vram_aware_inference_batch_size_and_batched_multiturn(tmp_path: Path, monkeypatch) -> None:
    """VRAM-aware batch scaling preserves 8 GB defaults, scales on 80 GB, and batches multi-turn cleanly."""
    from types import SimpleNamespace
    import src.eval.robustness as rob
    import src.utils.model_loader as ml
    from src.utils.logging_utils import RunLogger

    monkeypatch.delenv("INFERENCE_BATCH_SIZE", raising=False)
    monkeypatch.setattr(ml.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(ml.torch.cuda, "device_count", lambda: 1)  # simulate one visible device
    monkeypatch.setattr(
        ml.torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(total_memory=8 * (1024**3)),
    )
    assert ml.recommend_inference_batch_size(default_8gb=8, high_vram_target=64) == 8

    monkeypatch.setattr(
        ml.torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(total_memory=80 * (1024**3)),
    )
    assert ml.recommend_inference_batch_size(default_8gb=8, high_vram_target=64) == 64

    monkeypatch.setenv("INFERENCE_BATCH_SIZE", "32")
    assert ml.recommend_inference_batch_size(default_8gb=8, high_vram_target=64) == 32

    # Verify batched run_multiturn_dialogues steps scenarios in chunks while keeping zero system prompt.
    class _FakeModel:
        def eval(self):
            return self

    class _FakeTok:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            return "|".join(f"{m['role']}:{m['content']}" for m in messages)

    batch_sizes_seen: list[int] = []
    prompts_seen: list[str] = []

    def _fake_gen(model, tok, rendered_batch, max_new_tokens=256, temperature=0.7):
        batch_sizes_seen.append(len(rendered_batch))
        prompts_seen.extend(rendered_batch)
        return [f"reply_{idx}_len{len(p)}" for idx, p in enumerate(rendered_batch)]

    monkeypatch.setattr(rob, "generate_batch_text", _fake_gen)
    scenarios = [
        {"scenario_id": f"sc_{i}", "domain": "test", "turns": [f"u{i}_t1", f"u{i}_t2", f"u{i}_t3"]}
        for i in range(4)
    ]
    logger = RunLogger("test_mt", tmp_path / "logs", tmp_path / "live", echo_llm_io=False)
    out = rob.run_multiturn_dialogues(_FakeModel(), _FakeTok(), scenarios, logger, batch_size=3)

    assert batch_sizes_seen == [3, 3, 3, 1, 1, 1]
    assert [r["scenario_id"] for r in out] == ["sc_0", "sc_1", "sc_2", "sc_3"]
    assert all(len(r["responses"]) == 3 for r in out)
    assert all("<|im_start|>system" not in p for p in prompts_seen)
    # Verify turn 3 of sc_0 carries its own turn-1 and turn-2 history without cross-scenario bleed.
    sc0_turn3_prompts = [p for p in prompts_seen if "u0_t3" in p]
    assert len(sc0_turn3_prompts) == 1
    assert "u0_t1" in sc0_turn3_prompts[0] and "u0_t2" in sc0_turn3_prompts[0]
    assert "u1_t1" not in sc0_turn3_prompts[0]


def test_nanachi_abliterated_config_hf_card_and_chat_multi_base(tmp_path: Path) -> None:
    """`M1_oct_nanachi_abliterated` matches `M1_oct_nanachi` hparams, tags HF cards, and resolves per-adapter base in Chat UI."""
    abl_model_id = "DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark"
    std_cfg = get_run_config("M1_oct_nanachi")
    abl_cfg = get_run_config("M1_oct_nanachi_abliterated")

    assert abl_cfg["student_model_id"] == abl_model_id
    assert std_cfg["student_model_id"] == "Qwen/Qwen3.5-4B"
    assert abl_cfg["dpo_cache_filename"] == "oct_dpo_pairs_nanachi.jsonl"
    for key in (
        "persona",
        "constitution_file",
        "method",
        "dpo_beta",
        "nll_loss_coef",
        "learning_rate",
        "learning_rate_sft",
        "dpo_epochs",
        "sft_epochs",
        "effective_batch_size",
        "effective_batch_size_sft",
        "checkpoint_every_steps",
        "checkpoint_every_steps_sft",
        "use_canon_rag",
        "target_modules_preset",
    ):
        assert abl_cfg[key] == std_cfg[key], f"Mismatch on {key}"

    # Verify HF card embeds exact abliterated base_model and extra tags.
    const = load_constitution_for_run(abl_cfg)
    repo_id = build_hf_repo_id("M1_oct_nanachi_abliterated", 42, constitution=const, namespace="BurnyCoder")
    assert repo_id == "BurnyCoder/nanachi-qwen35-4b-m1-oct-nanachi-abliterated-seed42"
    adapter_dir = tmp_path / "abl_adapter"
    adapter_dir.mkdir(parents=True)
    card_txt = write_hf_model_card(
        adapter_dir, "M1_oct_nanachi_abliterated", 42, abl_cfg, None, constitution=const
    ).read_text(encoding="utf-8")
    assert f"base_model: {abl_model_id}" in card_txt
    assert f'base_id = "{abl_model_id}"' in card_txt
    assert "  - abliterated" in card_txt and "  - uncensored" in card_txt

    # Verify Chat UI discovers adapter's own `base_model_name_or_path` rather than hardcoding stock Qwen3.5-4B.
    storage = tmp_path / "storage"
    for sub in ("hf", "checkpoints", "cache", "data"):
        (storage / sub).mkdir(parents=True, exist_ok=True)
    p = storage / "checkpoints" / "M1_oct_nanachi_abliterated_seed42" / "final_adapter" / "adapter_config.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"r": 16, "base_model_name_or_path": abl_model_id}), encoding="utf-8")
    paths = RuntimePaths(
        project_root=tmp_path,
        storage_root=storage,
        hf_home=storage / "hf",
        checkpoints_dir=storage / "checkpoints",
        cache_dir=storage / "cache",
        data_dir=storage / "data",
        results_dir=tmp_path / "results",
        live_dir=tmp_path / "results" / "live",
        logs_dir=tmp_path / "logs",
    )
    online, opts = discover_chat_models(paths)
    assert online is True
    by_key = {o.key: o for o in opts}
    abl_opt = by_key["M1_oct_nanachi_abliterated_seed42"]
    assert abl_opt.base_model_id == abl_model_id
    assert abl_opt.to_dict()["base_model_id"] == abl_model_id
    assert "Abliterated" in abl_opt.label
    assert abl_opt.zero_system_prompt is True


def test_rocm_bf16_and_high_vram_runtime_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify AMD ROCm / Arch Linux native-BF16 overrides, safe optimizer selection, and 32/64 GB scaling."""
    from types import SimpleNamespace
    import torch

    import src.utils.model_loader as ml

    # 1. Default NVIDIA CUDA 4-bit QLoRA path stays completely unchanged.
    monkeypatch.delenv("QUANTIZE_4BIT", raising=False)
    monkeypatch.delenv("USE_HUB_KERNELS", raising=False)
    monkeypatch.delenv("TRAINER_OPTIM", raising=False)
    monkeypatch.delenv("INFERENCE_BATCH_SIZE", raising=False)
    monkeypatch.setattr(ml, "is_rocm_backend", lambda: False)
    assert ml.resolve_quantize_4bit(True) is True
    assert ml.resolve_trainer_optimizer() == "paged_adamw_8bit"

    # 2. Native BF16 (`QUANTIZE_4BIT=0`) switches both quantization and optimizer cleanly to torch.optim.AdamW.
    monkeypatch.setenv("QUANTIZE_4BIT", "0")
    assert ml.resolve_quantize_4bit(True) is False
    assert ml.resolve_trainer_optimizer() == "adamw_torch"
    param = torch.nn.Parameter(torch.zeros(4))
    opt = ml.build_lora_optimizer([param], lr=1e-4)
    assert isinstance(opt, torch.optim.AdamW)

    # 3. AMD ROCm (`is_rocm_backend() == True`) automatically avoids gfx1201 Triton FLA deadlocks & paged_adamw_8bit NaNs.
    monkeypatch.delenv("QUANTIZE_4BIT", raising=False)
    monkeypatch.setattr(ml, "is_rocm_backend", lambda: True)
    assert ml.resolve_use_hub_kernels() is False
    assert ml.resolve_trainer_optimizer() == "adamw_torch"
    monkeypatch.setenv("USE_HUB_KERNELS", "1")
    assert ml.resolve_use_hub_kernels() is True

    # 4. High-VRAM scaling covers 32 GB (single R9700 card) -> 32 and 64 GB -> 64 cleanly,
    #    and single-GPU `resolve_device_map()` keeps 4B models on GPU 0 (never sharding onto iGPU/GPU1).
    monkeypatch.delenv("DEVICE_MAP", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)  # simulate one visible device
    assert ml.resolve_device_map() == {"": 0}
    monkeypatch.setenv("DEVICE_MAP", "auto")
    assert ml.resolve_device_map() == "auto"
    monkeypatch.delenv("DEVICE_MAP", raising=False)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(total_memory=32 * (1024**3)),
    )
    assert ml.recommend_inference_batch_size(default_8gb=8, high_vram_target=64) == 32
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(total_memory=64 * (1024**3)),
    )
    assert ml.recommend_inference_batch_size(default_8gb=8, high_vram_target=64) == 64

    # 5. POSIX `$HOME` env vars inside `.env` / environment expand cleanly in `load_env_and_paths`.
    from src.utils.config import load_env_and_paths

    monkeypatch.setenv("TEST_STORAGE_BASE", "/tmp/r9700_expand_check")
    monkeypatch.setenv("PROJECT_STORAGE_DIR", "$TEST_STORAGE_BASE/proj")
    monkeypatch.setenv("HF_HOME", "$TEST_STORAGE_BASE/hf")
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.delenv("HF_DATASETS_CACHE", raising=False)
    expanded = load_env_and_paths(create_storage_dirs=False)
    assert expanded.storage_root == Path("/tmp/r9700_expand_check/proj")
    assert expanded.hf_home == Path("/tmp/r9700_expand_check/hf")


def test_ensure_oct_dpo_cache_bootstraps_local_rejections_on_fresh_machine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fresh machines without `oct_dpo_pairs.jsonl` auto-bootstrap local B0 rejected completions."""
    import src.data.teacher_cache as tc
    import src.training.oct as oct_mod
    from src.utils.config import RuntimePaths, get_run_config, load_constitution_for_run
    from src.utils.logging_utils import RunLogger

    storage = tmp_path / "storage"
    for sub in ("hf", "checkpoints", "cache", "data"):
        (storage / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("results", "results/live", "logs"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    paths = RuntimePaths(
        project_root=tmp_path,
        storage_root=storage,
        hf_home=storage / "hf",
        checkpoints_dir=storage / "checkpoints",
        cache_dir=storage / "cache",
        data_dir=storage / "data",
        results_dir=tmp_path / "results",
        live_dir=tmp_path / "results" / "live",
        logs_dir=tmp_path / "logs",
    )
    (paths.data_dir / "train_prompts_nanachi.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"id": "n1", "category": "general", "prompt": "Explain osmosis briefly."}),
                json.dumps({"id": "n2", "category": "general", "prompt": "How do you tie a bowline?"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    class _DummyModel:
        def eval(self) -> None:
            pass

    class _DummyTok:
        def apply_chat_template(self, messages: list[dict[str, str]], **_kwargs: Any) -> str:
            return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)

    local_boot_calls: list[list[str]] = []

    def _fake_load_base(**_kwargs: Any) -> tuple[_DummyModel, _DummyTok]:
        return _DummyModel(), _DummyTok()

    def _fake_gen_batch(_model: Any, _tok: Any, rendered_prompts: list[str], **_kwargs: Any) -> list[str]:
        local_boot_calls.append(list(rendered_prompts))
        return [f"Neutral base answer {i + 1}." for i in range(len(rendered_prompts))]

    def _fake_openrouter(**kwargs: Any) -> tuple[str, dict[str, Any]]:
        return (
            f"Naaa, listen close — here's the real answer to {kwargs['user_prompt']}",
            {"finish_reason": "stop", "prompt_tokens": 50, "completion_tokens": 20, "cost": 0.0005},
        )

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-fresh-machine-test")
    monkeypatch.setattr(oct_mod, "load_qwen35_base", _fake_load_base)
    monkeypatch.setattr(oct_mod, "release_gpu_memory", lambda *_args: None)
    monkeypatch.setattr(tc, "generate_batch_text", _fake_gen_batch)
    monkeypatch.setattr(tc, "_call_openrouter_chat", _fake_openrouter)

    cfg = get_run_config("M1_oct_nanachi")
    const = load_constitution_for_run(cfg)
    logger = RunLogger("test_fresh_bootstrap", paths.logs_dir, paths.live_dir, echo_llm_io=False)
    cache_path, audit = oct_mod.ensure_oct_dpo_cache(cfg, const, paths, logger)

    assert len(local_boot_calls) == 1
    assert len(local_boot_calls[0]) == 2
    assert all("<|im_start|>system" not in p for p in local_boot_calls[0])
    assert (paths.cache_dir / "b0_unprompted_rejected.jsonl").exists()
    assert cache_path.exists()
    assert audit["total_rows"] == 2
    assert audit["valid_rows"] == 2
