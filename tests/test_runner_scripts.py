"""
Unit tests for single-command runner scripts (`scripts/manage.py`, `scripts/arch_rocm.sh`,
`scripts/win_run.cmd`, and `scripts/win_run.ps1`).

Global context:
    Verifies adapter alias/key resolution, idempotent `.env` creation, workflow step plans
    (`download`, `dashboard`, `chat`, `prepare-data`, `eval-nanachi`, `reproduce-pinkie`,
    `eval-pinkie-stage2-local`, `runpod`, `verify`, `test`, `reports`), ROCm/LF hygiene on
    `scripts/arch_rocm.sh`, and zero accidental `uv sync` invocations in ROCm workflows.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import scripts.manage as mgr


def test_adapter_resolution_and_model_aliases() -> None:
    """Short aliases and `all` resolve cleanly to the 4 live Hugging Face adapters and baselines."""
    all_specs = mgr.resolve_adapter_targets(["all"])
    assert [s.model_key for s in all_specs] == [
        "M1_oct_nanachi_seed42",
        "M1_oct_nanachi_abliterated_seed42",
        "M1_oct_seed42",
        "M1_oct_abliterated_seed42",
    ]
    dedup = mgr.resolve_adapter_targets(["nanachi", "M1_oct_nanachi_seed42", "pinkie"])
    assert [s.model_key for s in dedup] == ["M1_oct_nanachi_seed42", "M1_oct_seed42"]

    assert mgr.resolve_model_key("nanachi") == "M1_oct_nanachi_seed42"
    assert mgr.resolve_model_key("nanachi-abliterated") == "M1_oct_nanachi_abliterated_seed42"
    assert mgr.resolve_model_key("pinkie") == "M1_oct_seed42"
    assert mgr.resolve_model_key("pinkie-stage1") == "M1_oct_seed42_stage1_dpo"
    assert mgr.resolve_model_key("b1-nanachi") == "B1_base_system_prompt_nanachi"
    assert mgr.resolve_model_key("b0") == "B0_base_unprompted"

    with pytest.raises(ValueError, match="Unknown adapter"):
        mgr.resolve_adapter_targets(["nonexistent_pony"])


def test_setup_env_and_download_skips_existing_adapters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`write_default_env` pre-creates dirs idempotently; `build_download_steps` skips present adapters."""
    hf_dir = tmp_path / "hf"
    proj_dir = tmp_path / "proj"
    env_path, created = mgr.write_default_env(
        repo_root=tmp_path,
        hf_home=str(hf_dir),
        storage_dir=str(proj_dir),
        quantize_4bit="1",
        use_hub_kernels="0",
        inference_batch_size="32",
    )
    assert created is True
    assert env_path.exists()
    assert hf_dir.exists()
    assert (proj_dir / "checkpoints").exists()
    env_text = env_path.read_text(encoding="utf-8")
    assert "QUANTIZE_4BIT=1" in env_text
    assert f"PROJECT_STORAGE_DIR={proj_dir}" in env_text

    # Re-running without force preserves existing `.env`.
    _, created_again = mgr.write_default_env(repo_root=tmp_path, hf_home=str(hf_dir), storage_dir=str(proj_dir))
    assert created_again is False

    # Pre-populate one adapter and verify download skips it unless force=True.
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("PROJECT_STORAGE_DIR", raising=False)
    present_cfg = proj_dir / "checkpoints" / "M1_oct_nanachi_seed42" / "final_adapter" / "adapter_config.json"
    present_cfg.parent.mkdir(parents=True, exist_ok=True)
    present_cfg.write_text('{"r": 16}', encoding="utf-8")

    steps = mgr.build_download_steps(["nanachi", "pinkie"], repo_root=tmp_path, python_exe="python")
    assert len(steps) == 1
    assert "BurnyCoder/pinkie-pie-qwen35-4b-m1-oct-seed42" in steps[0].argv
    assert ("HF_HOME", str(hf_dir)) in steps[0].env_overrides

    forced_steps = mgr.build_download_steps(["nanachi"], repo_root=tmp_path, python_exe="python", force=True)
    assert len(forced_steps) == 1
    assert "BurnyCoder/nanachi-qwen35-4b-m1-oct-nanachi-seed42" in forced_steps[0].argv


def test_workflow_plans_cover_chat_eval_train_and_runpod(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All multi-step workflows produce exact isolated subprocess plans (supporting `--dry-run`)."""
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("PROJECT_STORAGE_DIR", str(tmp_path / "proj"))
    parser = mgr.build_parser()

    # 1. `chat nanachi` auto-downloads missing adapter then starts Terminal REPL (and forwards extra flags).
    chat_args = mgr.parse_cli(["chat", "nanachi", "--dry-run", "--temperature", "0.8"])
    assert chat_args.dry_run is True
    chat_steps = mgr.build_workflow_plan(chat_args, repo_root=tmp_path, python_exe="python")
    assert len(chat_steps) == 2
    assert "download" in chat_steps[0].argv
    assert chat_steps[1].argv == (
        "python", "-m", "src.pipeline", "chat", "--model", "M1_oct_nanachi_seed42", "--temperature", "0.8"
    )

    # 2. `chat b0` needs zero adapter downloads.
    b0_steps = mgr.build_workflow_plan(mgr.parse_cli(["chat", "b0"]), repo_root=tmp_path, python_exe="python")
    assert len(b0_steps) == 1
    assert b0_steps[0].argv == ("python", "-m", "src.pipeline", "chat", "--model", "B0_base_unprompted")

    # 3. `prepare-data` runs Pinkie, Nanachi, and stylometric classifier sequentially.
    prep_steps = mgr.build_workflow_plan(mgr.parse_cli(["prepare-data"]), repo_root=tmp_path, python_exe="python")
    assert [s.argv[-1] for s in prep_steps] == ["pinkie_pie", "nanachi", "train-stylometric-clf"]

    # 4. `eval-nanachi --no-download --publish` runs all 6 evals + 2 HF publishes + CPU build_all.
    en_steps = mgr.build_workflow_plan(
        mgr.parse_cli(["eval-nanachi", "--no-download", "--publish"]),
        repo_root=tmp_path,
        python_exe="python",
    )
    assert len(en_steps) == 9
    assert en_steps[2].argv[-1] == "--run-calibration-judge"
    assert en_steps[5].argv[-1] == "--run-calibration-judge"
    assert en_steps[-1].argv == ("python", "-m", "src.reporting.build_all")

    # 5. `reproduce-pinkie` isolates Stage 1 & Stage 2 in separate OS processes, runs M2_opcd, evals, pairwise, reports.
    rp_steps = mgr.build_workflow_plan(
        mgr.parse_cli(["reproduce-pinkie"]),
        repo_root=tmp_path,
        python_exe="python",
    )
    assert len(rp_steps) == 9
    assert ("--stage", "stage1") == rp_steps[0].argv[-2:]
    assert ("--stage", "stage2") == rp_steps[1].argv[-2:]
    assert "backfill-pairwise" in rp_steps[-2].argv
    assert "src.reporting.build_all" in rp_steps[-1].argv

    # 6. `eval-pinkie-stage2-local` scopes `HF_HUB_OFFLINE=1` strictly to Stage 2 training.
    loc_steps = mgr.build_workflow_plan(
        mgr.parse_cli(["eval-pinkie-stage2-local"]),
        repo_root=tmp_path,
        python_exe="python",
    )
    assert ("HF_HUB_OFFLINE", "1") in loc_steps[0].env_overrides
    assert ("HF_HUB_OFFLINE", "1") not in loc_steps[1].env_overrides

    # 7. `runpod M1_oct_abliterated` prepares DPO cache then invokes self-cleaning cloud runner.
    pod_steps = mgr.build_workflow_plan(
        mgr.parse_cli(["runpod", "M1_oct_abliterated"]),
        repo_root=tmp_path,
        python_exe="python",
    )
    assert len(pod_steps) == 2
    assert "prepare-dpo-cache" in pod_steps[0].argv
    assert "--pod-name" in pod_steps[1].argv and "pinkie-abliterated-oct" in pod_steps[1].argv


def test_arch_rocm_and_windows_wrapper_hygiene() -> None:
    """`scripts/arch_rocm.sh` uses strict LF endings, unsets LD_LIBRARY_PATH, and avoids `uv sync`."""
    repo_root = Path(__file__).resolve().parents[1]
    sh_path = repo_root / "scripts" / "arch_rocm.sh"
    cmd_path = repo_root / "scripts" / "win_run.cmd"
    ps_path = repo_root / "scripts" / "win_run.ps1"
    assert sh_path.exists() and cmd_path.exists() and ps_path.exists()

    raw_bytes = sh_path.read_bytes()
    assert b"\r\n" not in raw_bytes, "scripts/arch_rocm.sh MUST use Unix LF line endings for Arch Linux!"
    sh_text = raw_bytes.decode("utf-8")
    assert sh_text.startswith("#!/usr/bin/env bash\n")
    assert "unset LD_LIBRARY_PATH" in sh_text
    assert "export UV_NO_SYNC=1" in sh_text
    assert 'QUANTIZE_4BIT="${QUANTIZE_4BIT:-1}"' in sh_text
    assert "uv sync" not in sh_text
    assert 'exec "${REPO_ROOT}/.venv/bin/python" "${REPO_ROOT}/scripts/manage.py"' in sh_text

    cmd_text = cmd_path.read_text(encoding="utf-8")
    assert "uv run python scripts/manage.py %*" in cmd_text
    assert "uv sync --python 3.12" in cmd_text
    assert not any(
        "executionpolicy" in line.lower()
        for line in cmd_text.splitlines()
        if not line.lstrip().upper().startswith("REM")
    )

    ps_text = ps_path.read_text(encoding="utf-8")
    assert "scripts/manage.py" in ps_text
    assert "uv sync --python 3.12" in ps_text
