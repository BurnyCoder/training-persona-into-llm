"""
Unit tests verifying Pinkie Pie OpenRouter (`qwen/qwen4-35b-a3b`) Stage-1 OCT configuration,
DPO cache path resolution, OpenRouter automatic recovery passes, and RunPod safety invariants
(secret-free upload bundle, protected pre-existing pod allowlist, unconditional `try/finally`
pod deletion on both success and failure).
"""

from __future__ import annotations

import json
import subprocess
import tarfile
from pathlib import Path
from typing import Any

import pytest

from scripts.runpod_train_oct import (
    build_upload_bundle,
    delete_pod_verified,
    render_remote_train_script,
    run_remote_oct_training,
    verify_downloaded_outputs,
)
from src.data.teacher_cache import generate_oct_dpo_cache_openrouter
from src.training.oct import resolve_oct_dpo_cache_paths
from src.utils.config import RuntimePaths, get_run_config, load_constitution
from src.utils.logging_utils import RunLogger


def _make_runtime_paths(root: Path) -> RuntimePaths:
    storage = root / "storage"
    for sub in ("hf", "checkpoints", "cache", "data"):
        (storage / sub).mkdir(parents=True, exist_ok=True)
    return RuntimePaths(
        project_root=root,
        storage_root=storage,
        hf_home=storage / "hf",
        checkpoints_dir=storage / "checkpoints",
        cache_dir=storage / "cache",
        data_dir=storage / "data",
        results_dir=root / "results",
        live_dir=root / "results" / "live",
        logs_dir=root / "logs",
    )


def test_pinkie_m1_oct_openrouter_config_and_cache_paths(tmp_path: Path) -> None:
    """`M1_oct` uses OpenRouter `qwen/qwen4-35b-a3b`, Canon RAG, `max_tokens=1536`, and dedicated cache."""
    cfg = get_run_config("M1_oct")
    assert cfg["teacher_backend"] == "openrouter"
    assert cfg["teacher_openrouter_model"] == "qwen/qwen4-35b-a3b"
    assert cfg["use_canon_rag"] is True
    assert cfg["teacher_max_tokens"] == 1536
    assert cfg["checkpoint_every_steps_sft"] == 20

    paths = _make_runtime_paths(tmp_path)
    cache_path, reuse_paths = resolve_oct_dpo_cache_paths(cfg, paths)
    assert cache_path == paths.cache_dir / "oct_dpo_pairs_pinkie_qwen4.jsonl"
    assert reuse_paths == [paths.cache_dir / "oct_dpo_pairs.jsonl"]


def test_openrouter_dpo_recovery_pass_retries_transient_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Transient OpenRouter failures on pass 0 are recovered cleanly on recovery pass 1."""
    import src.data.teacher_cache as tc

    rej_cache = tmp_path / "oct_dpo_pairs.jsonl"
    rej_cache.write_text(
        "\n".join(
            [
                json.dumps({"prompt": "P1", "rejected_text": "Neutral answer 1."}),
                json.dumps({"prompt": "P2", "rejected_text": "Neutral answer 2."}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-test-dummy-key")

    attempts: dict[str, int] = {"P1": 0, "P2": 0}

    def _flaky_call(**kwargs: Any):
        p = kwargs["user_prompt"]
        attempts[p] += 1
        if p == "P2" and attempts[p] == 1:
            raise RuntimeError("Transient HTTP 429")
        return f"Okey-dokey-lokey! Answer for {p}!", {"finish_reason": "stop", "cost": 0.0003}

    monkeypatch.setattr(tc, "_call_openrouter_chat", _flaky_call)
    out_p = tmp_path / "oct_dpo_pairs_pinkie_qwen4.jsonl"
    logger = RunLogger("test_or_rec", tmp_path / "logs", tmp_path / "live", echo_llm_io=False)
    const = load_constitution(persona="pinkie_pie")

    generate_oct_dpo_cache_openrouter(
        prompts=[{"id": "t1", "prompt": "P1"}, {"id": "t2", "prompt": "P2"}],
        constitution=const,
        retriever=None,
        out_path=out_p,
        logger=logger,
        teacher_model_id="qwen/qwen4-35b-a3b",
        reuse_rejected_from=[rej_cache],
        max_workers=2,
        max_tokens=1536,
        recovery_passes=2,
        recovery_cooldown_s=0.0,
    )

    rows = [json.loads(l) for l in out_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 2
    assert {r["id"] for r in rows} == {"t1", "t2"}
    assert attempts == {"P1": 1, "P2": 2}
    assert all(r["valid"] is True for r in rows)


def test_runpod_bundle_is_secret_free_and_matches_cached_ids(tmp_path: Path) -> None:
    """Upload bundle excludes `.env`/secrets, matches train_prompts to cached DPO IDs, and skips evals."""
    storage = tmp_path / "storage"
    (storage / "data").mkdir(parents=True)
    (storage / "cache").mkdir(parents=True)
    (storage / ".env").write_text("OPENROUTER_API_KEY=should_never_upload\n", encoding="utf-8")

    # 60 train prompts, 55 present in DPO cache (all valid) -> bundle slices cleanly to 55 matched prompts!
    prompts = [{"id": f"train_{i:04d}", "prompt": f"Question {i}?"} for i in range(60)]
    (storage / "data" / "train_prompts.jsonl").write_text(
        "\n".join(json.dumps(p) for p in prompts) + "\n", encoding="utf-8"
    )
    dpo_rows = [
        {
            "id": f"train_{i:04d}",
            "prompt": f"Question {i}?",
            "chosen_text": f"Yay! Answer {i}!",
            "rejected_text": f"Answer {i}.",
            "valid": True,
        }
        for i in range(55)
    ]
    (storage / "cache" / "oct_dpo_pairs_pinkie_qwen4.jsonl").write_text(
        "\n".join(json.dumps(r) for r in dpo_rows) + "\n", encoding="utf-8"
    )
    (storage / "cache" / "stylometric_classifiers.pkl").write_bytes(b"mock_pkl")

    bundle = tmp_path / "bundle.tar.gz"
    info = build_upload_bundle("M1_oct", storage_root=storage, bundle_path=bundle)
    assert info["matched_prompts"] == 55
    assert info["total_prompts"] == 60
    assert info["valid_dpo_pairs"] == 55

    with tarfile.open(bundle, "r:gz") as tar:
        names = tar.getnames()
    assert "data/train_prompts.jsonl" in names
    assert "cache/oct_dpo_pairs_pinkie_qwen4.jsonl" in names
    assert "cache/stylometric_classifiers.pkl" in names
    assert all(".env" not in n.lower() and "secret" not in n.lower() for n in names)

    script = render_remote_train_script("M1_oct", seed=42, git_ref="main")
    assert "--stage stage1" in script
    assert "--stage stage2" in script
    assert "src.pipeline eval" not in script


def test_runpod_protected_pod_guard_and_unconditional_delete_on_failure(tmp_path: Path) -> None:
    """Protected pods (e.g., Nanachi) can never be deleted, and new pods are deleted even on SSH failure."""
    # Guard 1: Direct deletion attempt against protected pod MUST raise ValueError immediately.
    with pytest.raises(ValueError, match="PROTECTED POD"):
        delete_pod_verified("q9bey9qdy2yexk", protected_pod_ids={"q9bey9qdy2yexk"})

    # Guard 2: Simulated SSH training crash still triggers `runpodctl pod delete <new_pod_id>` in `finally`.
    storage = tmp_path / "storage"
    (storage / "data").mkdir(parents=True)
    (storage / "cache").mkdir(parents=True)
    prompts = [{"id": f"train_{i:04d}", "prompt": f"Q{i}?"} for i in range(55)]
    (storage / "data" / "train_prompts.jsonl").write_text(
        "\n".join(json.dumps(p) for p in prompts) + "\n", encoding="utf-8"
    )
    (storage / "cache" / "oct_dpo_pairs_pinkie_qwen4.jsonl").write_text(
        "\n".join(
            json.dumps(
                {"id": f"train_{i:04d}", "prompt": f"Q{i}?", "chosen_text": "Yay!", "rejected_text": "Ok.", "valid": True}
            )
            for i in range(55)
        )
        + "\n",
        encoding="utf-8",
    )
    fake_key = tmp_path / "fake_key"
    fake_key.write_text("dummy", encoding="utf-8")

    commands_seen: list[list[str]] = []
    deleted_pods: list[str] = []

    def _fake_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        commands_seen.append(list(cmd))
        if cmd[:3] == ["runpodctl", "pod", "list"]:
            pods = [{"id": "q9bey9qdy2yexk", "name": "nanachi-m1-oct-h100"}]
            if "pinkie_new_123" not in deleted_pods and any("create" in c for c in commands_seen):
                pods.append({"id": "pinkie_new_123", "name": "pinkie-m1-oct-qwen4"})
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(pods), stderr="")
        if cmd[:3] == ["runpodctl", "pod", "create"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps({"id": "pinkie_new_123", "gpuId": "NVIDIA A100-SXM4-80GB", "costPerHr": 2.19}),
                stderr="",
            )
        if cmd[:3] == ["runpodctl", "pod", "get"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps(
                    {
                        "id": "pinkie_new_123",
                        "ssh": {"ip": "127.0.0.1", "port": 22222, "ssh_key": {"path": str(fake_key)}},
                    }
                ),
                stderr="",
            )
        if cmd[:3] == ["runpodctl", "pod", "delete"]:
            deleted_pods.append(cmd[3])
            return subprocess.CompletedProcess(cmd, 0, stdout="deleted", stderr="")
        if cmd[0] == "ssh" and "SSH_READY" in cmd[-1]:
            return subprocess.CompletedProcess(cmd, 0, stdout="SSH_READY\n", stderr="")
        if cmd[0] == "scp":
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[0] == "ssh" and "remote_train.sh" in cmd[-1]:
            # Simulate a mid-training failure!
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Simulated CUDA error")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with pytest.raises(RuntimeError, match="Remote training script failed"):
        run_remote_oct_training(
            run_id="M1_oct",
            seed=42,
            git_ref="main",
            gpu_ids=["NVIDIA A100-SXM4-80GB"],
            pod_name="pinkie-m1-oct-qwen4",
            storage_root=storage,
            download_dir=tmp_path / "dl",
            runner=_fake_runner,
        )

    assert deleted_pods == ["pinkie_new_123"]
    assert "q9bey9qdy2yexk" not in deleted_pods


def test_verify_downloaded_outputs_checks_both_adapters_and_telemetry(tmp_path: Path) -> None:
    """Tarball validator passes only when Stage-1 adapter, Stage-2 adapter, and live JSONL are non-empty."""
    tar_ok = tmp_path / "ok.tar.gz"
    files = {
        "storage/checkpoints/M1_oct_seed42_stage1_dpo_final_adapter/adapter_model.safetensors": b"s1_weights",
        "storage/checkpoints/M1_oct_seed42_final_adapter/adapter_model.safetensors": b"s2_weights",
        "repo/results/live/M1_oct_seed42.jsonl": b'{"step": 1}\n',
    }
    with tarfile.open(tar_ok, "w:gz") as tar:
        for rel, data in files.items():
            p = tmp_path / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            tar.add(p, arcname=rel)

    members = verify_downloaded_outputs(tar_ok, run_id="M1_oct", seed=42)
    assert len(members) == 3


def test_runpod_runner_supports_abliterated_nanachi_model_and_isolates_persona_bundle(tmp_path: Path) -> None:
    """RunPod runner pre-downloads the run's exact abliterated `student_model_id` and excludes Pinkie files for Nanachi."""
    storage = tmp_path / "storage"
    (storage / "data").mkdir(parents=True)
    (storage / "cache").mkdir(parents=True)
    # Place Pinkie-only files alongside Nanachi files to ensure cross-persona bundle isolation.
    (storage / "data" / "pinkie_train_canon.jsonl").write_text('{"line": "hi"}\n', encoding="utf-8")
    (storage / "cache" / "stylometric_classifiers.pkl").write_bytes(b"pinkie_only")

    prompts = [{"id": f"n_{i:04d}", "prompt": f"Prompt {i}?"} for i in range(60)]
    (storage / "data" / "train_prompts_nanachi.jsonl").write_text(
        "\n".join(json.dumps(p) for p in prompts) + "\n", encoding="utf-8"
    )
    dpo_rows = [
        {"id": f"n_{i:04d}", "prompt": f"Prompt {i}?", "chosen_text": "Nnaa... ok.", "rejected_text": "Ok.", "valid": True}
        for i in range(55)
    ]
    (storage / "cache" / "oct_dpo_pairs_nanachi.jsonl").write_text(
        "\n".join(json.dumps(r) for r in dpo_rows) + "\n", encoding="utf-8"
    )

    bundle = tmp_path / "nanachi_abl_bundle.tar.gz"
    info = build_upload_bundle("M1_oct_nanachi_abliterated", storage_root=storage, bundle_path=bundle)
    assert info["matched_prompts"] == 55
    assert info["dpo_cache_name"] == "oct_dpo_pairs_nanachi.jsonl"
    with tarfile.open(bundle, "r:gz") as tar:
        names = tar.getnames()
    assert names == ["data/train_prompts_nanachi.jsonl", "cache/oct_dpo_pairs_nanachi.jsonl"]

    script = render_remote_train_script("M1_oct_nanachi_abliterated", seed=42, git_ref="main")
    abl_id = "DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark"
    assert f"export RUNPOD_MODEL_ID={abl_id}" in script or f"export RUNPOD_MODEL_ID='{abl_id}'" in script
    assert 'snapshot_download("' not in script
    assert "<<'PYEOF'" in script
    assert "SMOKE_OK" in script
    assert "--stage stage1" in script and "--stage stage2" in script
    assert "src.pipeline eval" not in script


def test_pinkie_abliterated_config_bundle_hf_card_and_chat_multi_base(tmp_path: Path) -> None:
    """`M1_oct_abliterated` mirrors `M1_oct` hparams/Qwen4 DPO cache on the abliterated base cleanly."""
    from src.dashboard.chat_engine import discover_chat_models
    from src.reporting.hf_publish import build_hf_repo_id, write_hf_model_card
    from src.utils.config import get_persona_id, load_constitution_for_run

    abl_id = "DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark"
    std_cfg = get_run_config("M1_oct")
    abl_cfg = get_run_config("M1_oct_abliterated")

    # 1. Exact hyperparameter and Qwen4 DPO cache parity with M1_oct; only base model differs.
    assert abl_cfg["student_model_id"] == abl_id
    assert std_cfg["student_model_id"] == "Qwen/Qwen3.5-4B"
    assert get_persona_id(abl_cfg) == "pinkie_pie"
    assert abl_cfg["dpo_cache_filename"] == "oct_dpo_pairs_pinkie_qwen4.jsonl"
    for key in (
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
        "teacher_backend",
        "teacher_openrouter_model",
        "teacher_max_tokens",
        "target_modules_preset",
    ):
        assert abl_cfg[key] == std_cfg[key], f"Mismatch on {key}"

    # Deferred baselines also target the exact same abliterated base and Pinkie constitution.
    for base_run_id in ("B1_base_system_prompt_abliterated", "B0_base_unprompted_abliterated"):
        b_cfg = get_run_config(base_run_id)
        assert b_cfg["student_model_id"] == abl_id
        assert b_cfg["trainable"] is False
        assert load_constitution_for_run(b_cfg)["persona_id"] == "pinkie_pie"

    # 2. Secret-free RunPod upload bundle reuses Qwen4 Pinkie cache and includes Pinkie Canon RAG + stylometric clf.
    storage = tmp_path / "storage"
    (storage / "data").mkdir(parents=True)
    (storage / "cache").mkdir(parents=True)
    (storage / ".env").write_text("OPENROUTER_API_KEY=must_not_upload\n", encoding="utf-8")
    prompts = [{"id": f"train_{i:04d}", "prompt": f"Prompt {i}?"} for i in range(60)]
    (storage / "data" / "train_prompts.jsonl").write_text(
        "\n".join(json.dumps(p) for p in prompts) + "\n", encoding="utf-8"
    )
    (storage / "data" / "pinkie_train_canon.jsonl").write_text('{"line": "Yay!"}\n', encoding="utf-8")
    (storage / "data" / "mlp_episode_splits.json").write_text('{"train_episodes": []}\n', encoding="utf-8")
    (storage / "cache" / "stylometric_classifiers.pkl").write_bytes(b"mock_stylo")
    dpo_rows = [
        {"id": f"train_{i:04d}", "prompt": f"Prompt {i}?", "chosen_text": "Okey-dokey!", "rejected_text": "Ok.", "valid": True}
        for i in range(55)
    ]
    (storage / "cache" / "oct_dpo_pairs_pinkie_qwen4.jsonl").write_text(
        "\n".join(json.dumps(r) for r in dpo_rows) + "\n", encoding="utf-8"
    )

    bundle = tmp_path / "pinkie_abl_bundle.tar.gz"
    info = build_upload_bundle("M1_oct_abliterated", storage_root=storage, bundle_path=bundle)
    assert info["matched_prompts"] == 55
    assert info["valid_dpo_pairs"] == 55
    assert info["dpo_cache_name"] == "oct_dpo_pairs_pinkie_qwen4.jsonl"
    with tarfile.open(bundle, "r:gz") as tar:
        names = set(tar.getnames())
    assert {
        "data/train_prompts.jsonl",
        "cache/oct_dpo_pairs_pinkie_qwen4.jsonl",
        "data/pinkie_train_canon.jsonl",
        "data/mlp_episode_splits.json",
        "cache/stylometric_classifiers.pkl",
    }.issubset(names)
    assert all(".env" not in n.lower() and "secret" not in n.lower() for n in names)

    # 3. Remote training script targets the abliterated model, runs Stage 1 + Stage 2, and skips all evals.
    script = render_remote_train_script("M1_oct_abliterated", seed=42, git_ref="main")
    assert f"export RUNPOD_MODEL_ID={abl_id}" in script or f"export RUNPOD_MODEL_ID='{abl_id}'" in script
    assert "--run-id M1_oct_abliterated --seed 42 --stage stage1" in script
    assert "--run-id M1_oct_abliterated --seed 42 --stage stage2" in script
    assert "src.pipeline eval" not in script

    # 4. HF repo ID & model card carry exact Pinkie + abliterated metadata.
    const = load_constitution_for_run(abl_cfg)
    repo_id = build_hf_repo_id("M1_oct_abliterated", 42, constitution=const, namespace="BurnyCoder")
    assert repo_id == "BurnyCoder/pinkie-pie-qwen35-4b-m1-oct-abliterated-seed42"
    adapter_dir = tmp_path / "hf_adapter"
    adapter_dir.mkdir(parents=True)
    card_txt = write_hf_model_card(
        adapter_dir, "M1_oct_abliterated", 42, abl_cfg, None, constitution=const
    ).read_text(encoding="utf-8")
    assert f"base_model: {abl_id}" in card_txt
    assert "  - pinkie-pie" in card_txt
    assert "  - abliterated" in card_txt and "  - uncensored" in card_txt

    # 5. Chat UI discovers the abliterated Pinkie adapter paired with its exact base model ID.
    ckpt_cfg = storage / "checkpoints" / "M1_oct_abliterated_seed42" / "final_adapter" / "adapter_config.json"
    ckpt_cfg.parent.mkdir(parents=True, exist_ok=True)
    ckpt_cfg.write_text(json.dumps({"r": 16, "base_model_name_or_path": abl_id}), encoding="utf-8")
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
    opt = by_key["M1_oct_abliterated_seed42"]
    assert opt.persona == "pinkie_pie"
    assert opt.base_model_id == abl_id
    assert "Pinkie Pie" in opt.label and "Abliterated" in opt.label
    assert opt.zero_system_prompt is True
