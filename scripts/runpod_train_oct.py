"""
Self-cleaning RunPod GPU orchestrator for Open Character Training (OCT Stage 1 + Stage 2 ONLY).

Global context:
    Automates remote GPU training on a dedicated RunPod Secure Cloud pod completely isolated from
    any other active pods (e.g., Nanachi):
      1. Snapshots all pre-existing pod IDs into an immutable `protected_pod_ids` allowlist so no
         other pod can ever be modified or deleted.
      2. Bundles ONLY public training inputs (matched `train_prompts.jsonl`, completed OpenRouter
         DPO cache, optional `stylometric_classifiers.pkl`, train-only Canon RAG corpus) — strictly
         forbidding `.env` or any API keys/tokens from ever entering the upload archive.
      3. Creates a fresh Secure Cloud GPU pod via `runpodctl pod create --wait`, executes Stage 1
         DPO+NLL and Stage 2 Introspective SFT in separate fresh OS processes (zero formal evals!),
         and downloads ONLY the final LoRA adapters, introspection cache, live telemetry, and logs.
      4. Wraps the entire post-create lifecycle in `try / finally` so `runpodctl pod delete` runs
         unconditionally on success, error, or interrupt and verifies the pod is completely removed.

Grounded in:
    - RunPod CLI (`runpodctl pod create/get/list/delete`): https://docs.runpod.io/cli/overview
    - OpenSSH non-interactive batch flags (`ssh`, `scp`): https://man.openbsd.org/ssh_config
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

# Project root is one level above `scripts/runpod_train_oct.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.oct import resolve_oct_dpo_cache_paths
from src.utils.config import get_persona_id, get_run_config, load_env_and_paths


DEFAULT_GPU_FALLBACK_ORDER: tuple[str, ...] = (
    "NVIDIA A100-SXM4-80GB",
    "NVIDIA RTX PRO 6000 Blackwell Server Edition",
    "NVIDIA H100 80GB HBM3",
)
DEFAULT_RUNPOD_IMAGE = "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404"
DEFAULT_REPO_URL = "https://github.com/BurnyCoder/training-persona-into-llm.git"
_FORBIDDEN_BUNDLE_SUBSTRINGS = (".env", "secret", "token", "api_key", "id_rsa", "id_ed25519")


def _extract_json_payload(raw: str) -> Any:
    """Parse JSON from `runpodctl -o json` output even if leading warnings are printed."""
    text = (raw or "").strip()
    if not text:
        return None
    for idx, ch in enumerate(text):
        if ch in "{[":
            try:
                return json.loads(text[idx:])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"Could not parse JSON payload from runpodctl output: {text[:300]}")


def list_runpod_pods(
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[dict[str, Any]]:
    """Query `runpodctl pod list -o json` and return the current list of pods."""
    proc = runner(
        ["runpodctl", "pod", "list", "-o", "json"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"runpodctl pod list failed: {proc.stderr or proc.stdout}")
    parsed = _extract_json_payload(proc.stdout)
    if parsed is None:
        return []
    if not isinstance(parsed, list):
        raise ValueError(f"Expected JSON list from runpodctl pod list, got {type(parsed).__name__}")
    return parsed


def build_upload_bundle(
    run_id: str,
    storage_root: Path,
    bundle_path: Path,
    run_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Create a lightweight, secret-free `.tar.gz` bundle containing ONLY training inputs for RunPod.

    Local explanation:
        Matches `train_prompts[_<persona>].jsonl` strictly to IDs present in the completed Stage-1
        DPO cache so RunPod never attempts an OpenRouter call, includes train-only Canon RAG and
        `stylometric_classifiers.pkl` when applicable, and asserts zero `.env`/secret files enter
        the archive.
    """
    cfg = run_cfg or get_run_config(run_id)
    persona = get_persona_id(cfg)
    data_dir = storage_root / "data"
    cache_dir = storage_root / "cache"

    # Build a lightweight RuntimePaths view anchored at `storage_root` for cache path resolution.
    from src.utils.config import RuntimePaths

    fake_paths = RuntimePaths(
        project_root=PROJECT_ROOT,
        storage_root=storage_root,
        hf_home=storage_root / "hf_home",
        checkpoints_dir=storage_root / "checkpoints",
        cache_dir=cache_dir,
        data_dir=data_dir,
        results_dir=PROJECT_ROOT / "results",
        live_dir=PROJECT_ROOT / "results" / "live",
        logs_dir=PROJECT_ROOT / "logs",
    )
    dpo_cache_path, _ = resolve_oct_dpo_cache_paths(cfg, fake_paths)
    if not dpo_cache_path.exists():
        raise FileNotFoundError(
            f"Completed Stage-1 DPO cache missing at {dpo_cache_path}. "
            f"Run `uv run python -m src.pipeline prepare-dpo-cache --run-id {run_id}` first."
        )

    prompts_name = "train_prompts.jsonl" if persona == "pinkie_pie" else f"train_prompts_{persona}.jsonl"
    prompts_path = data_dir / prompts_name
    if not prompts_path.exists():
        raise FileNotFoundError(f"Training prompt pool missing at {prompts_path}")

    # Load DPO rows and deduplicate by prompt ID while verifying valid training pairs exist.
    dpo_rows_by_id: dict[str, dict[str, Any]] = {}
    for line in dpo_cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        dpo_rows_by_id[str(rec["id"])] = rec

    all_prompts = [
        json.loads(line)
        for line in prompts_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    matched_prompts = [p for p in all_prompts if str(p["id"]) in dpo_rows_by_id]
    n_valid = sum(1 for p in matched_prompts if dpo_rows_by_id[str(p["id"])].get("valid"))
    if n_valid < 50:
        raise ValueError(
            f"Too few valid DPO pairs ({n_valid}) in {dpo_cache_path} for RunPod training!"
        )

    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    bundled_members: list[str] = []
    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        matched_prompts_tmp = tmp_dir / prompts_name
        matched_prompts_tmp.write_text(
            "\n".join(json.dumps(p, ensure_ascii=False) for p in matched_prompts) + "\n",
            encoding="utf-8",
        )
        matched_dpo_tmp = tmp_dir / dpo_cache_path.name
        matched_dpo_tmp.write_text(
            "\n".join(
                json.dumps(dpo_rows_by_id[str(p["id"])], ensure_ascii=False)
                for p in matched_prompts
            )
            + "\n",
            encoding="utf-8",
        )

        items_to_pack: list[tuple[Path, str]] = [
            (matched_prompts_tmp, f"data/{prompts_name}"),
            (matched_dpo_tmp, f"cache/{dpo_cache_path.name}"),
        ]
        # Include Pinkie Pie train-only canon manifest & non-LLM stylometric classifier ONLY for Pinkie runs
        # so cross-persona Nanachi bundles carry zero Pinkie Pie data.
        if persona == "pinkie_pie":
            for src_p, arc_name in (
                (data_dir / "pinkie_train_canon.jsonl", "data/pinkie_train_canon.jsonl"),
                (data_dir / "mlp_episode_splits.json", "data/mlp_episode_splits.json"),
                (cache_dir / "stylometric_classifiers.pkl", "cache/stylometric_classifiers.pkl"),
            ):
                if src_p.exists():
                    items_to_pack.append((src_p, arc_name))

        with tarfile.open(bundle_path, "w:gz") as tar:
            for src_p, arc_name in items_to_pack:
                low = arc_name.lower()
                if any(bad in low for bad in _FORBIDDEN_BUNDLE_SUBSTRINGS):
                    raise ValueError(f"Refusing to bundle forbidden secret-like file: {arc_name}")
                tar.add(src_p, arcname=arc_name)
                bundled_members.append(arc_name)

    return {
        "bundle_path": str(bundle_path),
        "bundle_bytes": bundle_path.stat().st_size,
        "matched_prompts": len(matched_prompts),
        "total_prompts": len(all_prompts),
        "valid_dpo_pairs": n_valid,
        "dpo_cache_name": dpo_cache_path.name,
        "members": bundled_members,
    }


def render_remote_train_script(
    run_id: str,
    seed: int,
    git_ref: str,
    repo_url: str = DEFAULT_REPO_URL,
    student_model_id: str | None = None,
) -> str:
    """
    Generate the self-contained Linux bash script executed on the RunPod GPU pod.

    Local explanation:
        Resolves the exact `student_model_id` for `run_id` (supporting both stock `Qwen/Qwen3.5-4B`
        and abliterated BF16 safetensors variants), runs a fast pre-flight GPU loader & zero-sys
        invariant smoke check, executes Stage 1 DPO+NLL and Stage 2 Introspective SFT in two fresh
        OS processes (zero formal evals, zero Gemma-4 download), verifies both
        `final_adapter/adapter_model.safetensors` checkpoints exist, and creates
        `/workspace/oct_outputs.tar.gz` without heavy optimizer state.
    """
    resolved_model_id = student_model_id or str(get_run_config(run_id)["student_model_id"])
    q_run = shlex.quote(run_id)
    q_ref = shlex.quote(git_ref)
    q_repo = shlex.quote(repo_url)
    q_model = shlex.quote(resolved_model_id)
    return f"""#!/usr/bin/env bash
set -euo pipefail

echo "=== [RunPod OCT] Start UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
nvidia-smi
df -h /workspace

# Ensure uv is available on PATH.
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

# Fresh clone of exact pushed branch/commit (never contains .env or secrets).
rm -rf /workspace/repo
git clone --depth 1 --branch {q_ref} {q_repo} /workspace/repo
cd /workspace/repo
echo "Checked out commit: $(git rev-parse --short HEAD)"

# Install Python 3.12 + locked CUDA 12.8 dependencies on local NVMe (/tmp/venv) instead of
# network-mounted MooseFS (/workspace), avoiding ~10 min of cross-FS copy/import overhead.
export UV_PROJECT_ENVIRONMENT="/tmp/venv"
export UV_CACHE_DIR="/tmp/uv-cache"
uv sync --frozen
rm -rf /tmp/uv-cache

# Unpack uploaded training inputs into isolated /workspace/storage; keep HF weights on local NVMe.
mkdir -p /workspace/storage/data /workspace/storage/cache /workspace/storage/checkpoints /tmp/hf_home
tar -xzf /workspace/upload_bundle.tar.gz -C /workspace/storage

export PROJECT_STORAGE_DIR="/workspace/storage"
export HF_HOME="/tmp/hf_home"
export HUGGINGFACE_HUB_CACHE="/tmp/hf_home/hub"
export HF_DATASETS_CACHE="/tmp/hf_home/datasets"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export PYTHONUNBUFFERED=1
export RUNPOD_RUN_ID={q_run}
export RUNPOD_MODEL_ID={q_model}

echo "=== [RunPod OCT] Running fast pre-flight invariant unit tests on pod ==="
uv run pytest tests/test_nanachi_multi_persona.py tests/test_pinkie_openrouter_and_runpod.py -k "abliterated or nanachi_stage2_sft"

echo "=== [RunPod OCT] Pre-downloading base model weights ($RUNPOD_MODEL_ID) ==="
uv run python - <<'PYEOF'
import os
from huggingface_hub import snapshot_download

model_id = os.environ["RUNPOD_MODEL_ID"]
print(f"Downloading snapshot for {{model_id}}...", flush=True)
snapshot_download(model_id)
print("Snapshot download complete.", flush=True)
PYEOF

echo "=== [RunPod OCT] Pre-flight GPU loader, Hub kernel warmup & zero-system-prompt smoke test ==="
uv run python - <<'PYEOF'
import os
from src.utils.config import get_run_config
from src.utils.model_loader import (
    attach_qwen35_lora,
    format_chat_prompt,
    load_qwen35_base,
    release_gpu_memory,
)

cfg = get_run_config(os.environ["RUNPOD_RUN_ID"])
m, tok = load_qwen35_base(model_id=cfg["student_model_id"], quantize_4bit=True, for_training=False)
rendered = format_chat_prompt(tok, "Hello!", system_prompt=None, enable_thinking=False)
assert "<|im_start|>system" not in rendered, "Zero-system-prompt invariant violated!"
assert tok.eos_token == "<|im_end|>", f"Unexpected eos_token: {{tok.eos_token!r}}"
pm = attach_qwen35_lora(
    m,
    target_modules=cfg["lora"]["target_modules_full_lang"],
    r=cfg["lora"]["r"],
    lora_alpha=cfg["lora"]["lora_alpha"],
)
trainable = sum(p.numel() for p in pm.parameters() if p.requires_grad)
assert trainable > 0, "No trainable LoRA parameters attached!"
print("SMOKE_OK", cfg["student_model_id"], "trainable_params=", trainable, flush=True)
del pm, m, tok
release_gpu_memory()
PYEOF

echo "=== [RunPod OCT] Stage 1: Constitutional DPO + 0.5xNLL ({run_id}, seed={seed}) ==="
uv run python -m src.pipeline train --run-id {q_run} --seed {seed} --stage stage1

echo "=== [RunPod OCT] Stage 2 (fresh OS process, HF_HUB_OFFLINE=1): Introspective SFT ==="
HF_HUB_OFFLINE=1 uv run python -m src.pipeline train --run-id {q_run} --seed {seed} --stage stage2

echo "=== [RunPod OCT] Skipping all formal evals per user directive ==="

S1_WT="/workspace/storage/checkpoints/{run_id}_seed{seed}_stage1_dpo/final_adapter/adapter_model.safetensors"
S2_WT="/workspace/storage/checkpoints/{run_id}_seed{seed}/final_adapter/adapter_model.safetensors"
test -s "$S1_WT" || {{ echo "ERROR: Missing Stage-1 adapter $S1_WT"; exit 1; }}
test -s "$S2_WT" || {{ echo "ERROR: Missing Stage-2 adapter $S2_WT"; exit 1; }}

echo "=== [RunPod OCT] Packaging final adapters, introspection cache, live telemetry & logs ==="
rm -rf /workspace/export_stage
mkdir -p /workspace/export_stage/storage/checkpoints /workspace/export_stage/storage/cache /workspace/export_stage/repo/results/live /workspace/export_stage/repo/logs

cp -r "/workspace/storage/checkpoints/{run_id}_seed{seed}_stage1_dpo/final_adapter" \
  "/workspace/export_stage/storage/checkpoints/{run_id}_seed{seed}_stage1_dpo_final_adapter"
cp -r "/workspace/storage/checkpoints/{run_id}_seed{seed}/final_adapter" \
  "/workspace/export_stage/storage/checkpoints/{run_id}_seed{seed}_final_adapter"
if [ -f "/workspace/storage/checkpoints/{run_id}_seed{seed}_train_summary.json" ]; then
  cp "/workspace/storage/checkpoints/{run_id}_seed{seed}_train_summary.json" \
    /workspace/export_stage/storage/checkpoints/
fi
if [ -f "/workspace/storage/cache/oct_introspection_{run_id}_seed{seed}.jsonl" ]; then
  cp "/workspace/storage/cache/oct_introspection_{run_id}_seed{seed}.jsonl" \
    /workspace/export_stage/storage/cache/
fi
cp /workspace/repo/results/live/{run_id}_seed{seed}*.jsonl /workspace/export_stage/repo/results/live/
cp /workspace/repo/logs/{run_id}_seed{seed}* /workspace/export_stage/repo/logs/ 2>/dev/null || true

tar -czf /workspace/oct_outputs.tar.gz -C /workspace/export_stage .
ls -lh /workspace/oct_outputs.tar.gz
echo "=== [RunPod OCT] DONE UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
"""


def create_pod_with_fallback(
    pod_name: str,
    gpu_ids: list[str],
    image: str,
    container_disk_gb: int,
    volume_gb: int,
    protected_pod_ids: set[str],
    wait_timeout: str = "10m",
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Create a Secure Cloud GPU pod via `runpodctl pod create --wait`, trying fallback GPUs if needed."""
    last_err = ""
    for gpu_id in gpu_ids:
        cmd = [
            "runpodctl",
            "pod",
            "create",
            "--name",
            pod_name,
            "--cloud-type",
            "SECURE",
            "--gpu-id",
            gpu_id,
            "--gpu-count",
            "1",
            "--image",
            image,
            "--container-disk-in-gb",
            str(container_disk_gb),
            "--volume-in-gb",
            str(volume_gb),
            "--ports",
            "22/tcp",
            "--wait",
            "--wait-timeout",
            wait_timeout,
            "-o",
            "json",
        ]
        print(f"[RunPod] Requesting Secure Cloud pod '{pod_name}' with GPU '{gpu_id}'...", flush=True)
        proc = runner(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            pod_info = _extract_json_payload(proc.stdout)
            if not isinstance(pod_info, dict) or not pod_info.get("id"):
                raise RuntimeError(f"Unexpected pod create response: {proc.stdout[:400]}")
            pod_id = str(pod_info["id"])
            if pod_id in protected_pod_ids:
                raise RuntimeError(
                    f"Safety invariant violated: created pod_id {pod_id} is in protected_pod_ids!"
                )
            print(
                f"[RunPod] Pod READY: id={pod_id} | gpu={pod_info.get('gpuId', gpu_id)} "
                f"| cost=${pod_info.get('costPerHr', '?')}/hr",
                flush=True,
            )
            return pod_info
        last_err = (proc.stderr or proc.stdout).strip()
        print(f"[RunPod] GPU '{gpu_id}' unavailable/failed ({last_err[:200]}); trying next...", flush=True)

    raise RuntimeError(f"Failed to create RunPod pod across {gpu_ids}: {last_err}")


def delete_pod_verified(
    pod_id: str,
    protected_pod_ids: set[str],
    max_retries: int = 4,
    retry_delay_s: float = 3.0,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> bool:
    """
    Permanently delete ONLY `pod_id` via `runpodctl pod delete` and verify it is absent from `pod list`.

    Local explanation:
        Enforces two non-negotiable safety invariants:
          1. Raises `ValueError` immediately if `pod_id` belongs to `protected_pod_ids` (e.g., Nanachi).
          2. Retries deletion up to `max_retries` times and queries `runpodctl pod list` afterward
             to guarantee zero idle GPU or volume billing remains.
    """
    if pod_id in protected_pod_ids:
        raise ValueError(
            f"REFUSED TO DELETE PROTECTED POD '{pod_id}'! Protected IDs: {sorted(protected_pod_ids)}"
        )

    last_err = ""
    for attempt in range(1, max_retries + 1):
        proc = runner(
            ["runpodctl", "pod", "delete", pod_id],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            # Verify via pod list that the pod is truly gone from the account.
            remaining = list_runpod_pods(runner=runner)
            remaining_ids = {str(p.get("id")) for p in remaining if isinstance(p, dict)}
            if pod_id not in remaining_ids:
                print(
                    f"[RunPod] VERIFIED DELETED: pod '{pod_id}' removed. "
                    f"Remaining active pods: {sorted(remaining_ids)}",
                    flush=True,
                )
                return True
            last_err = f"Pod {pod_id} still appeared in pod list after delete attempt {attempt}"
        else:
            last_err = (proc.stderr or proc.stdout).strip()
        print(f"[RunPod] Delete attempt {attempt}/{max_retries} warning: {last_err}", flush=True)
        if attempt < max_retries and retry_delay_s > 0:
            time.sleep(retry_delay_s)

    raise RuntimeError(f"CRITICAL: Failed to confirm deletion of pod '{pod_id}': {last_err}")


def verify_downloaded_outputs(tar_path: Path, run_id: str, seed: int) -> list[str]:
    """Verify downloaded RunPod tarball contains non-empty Stage 1 & Stage 2 adapters + live telemetry."""
    if not tar_path.exists() or tar_path.stat().st_size == 0:
        raise FileNotFoundError(f"Downloaded output tarball missing or empty: {tar_path}")

    with tarfile.open(tar_path, "r:gz") as tar:
        members = {m.name.lstrip("./"): m.size for m in tar.getmembers()}

    req_s1 = f"storage/checkpoints/{run_id}_seed{seed}_stage1_dpo_final_adapter/adapter_model.safetensors"
    req_s2 = f"storage/checkpoints/{run_id}_seed{seed}_final_adapter/adapter_model.safetensors"
    req_live = f"repo/results/live/{run_id}_seed{seed}.jsonl"

    for req in (req_s1, req_s2, req_live):
        if req not in members or members[req] <= 0:
            raise ValueError(
                f"Downloaded tarball {tar_path} is missing required non-empty member '{req}'. "
                f"Found sample members: {sorted(members)[:15]}"
            )
    return sorted(members.keys())


def _ssh_base_args(ssh_key: str, known_hosts_path: Path, port: int) -> list[str]:
    """Construct non-interactive OpenSSH flags safe on Windows and Linux."""
    return [
        "-i",
        ssh_key,
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        f"UserKnownHostsFile={known_hosts_path}",
        "-o",
        "ConnectTimeout=20",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=10",
        "-p",
        str(port),
    ]


def _scp_base_args(ssh_key: str, known_hosts_path: Path, port: int) -> list[str]:
    """Construct non-interactive OpenSSH SCP flags (uses uppercase `-P` for port)."""
    return [
        "-i",
        ssh_key,
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        f"UserKnownHostsFile={known_hosts_path}",
        "-o",
        "ConnectTimeout=20",
        "-P",
        str(port),
    ]


def _wait_for_ssh_ready(
    ssh_key: str,
    known_hosts_path: Path,
    ip: str,
    port: int,
    max_attempts: int = 18,
    delay_s: float = 5.0,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> None:
    """Wait until SSH authentication succeeds cleanly on the newly provisioned pod."""
    cmd = ["ssh", *_ssh_base_args(ssh_key, known_hosts_path, port), f"root@{ip}", "echo SSH_READY"]
    for attempt in range(1, max_attempts + 1):
        proc = runner(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and "SSH_READY" in proc.stdout:
            return
        print(
            f"[RunPod] Waiting for SSH login ({attempt}/{max_attempts}): "
            f"{(proc.stderr or proc.stdout).strip()[:120]}",
            flush=True,
        )
        if delay_s > 0:
            time.sleep(delay_s)
    raise RuntimeError(f"Timed out waiting for SSH login on root@{ip}:{port}")


def run_remote_oct_training(
    run_id: str,
    seed: int,
    git_ref: str,
    gpu_ids: list[str],
    pod_name: str,
    storage_root: Path,
    download_dir: Path,
    image: str = DEFAULT_RUNPOD_IMAGE,
    container_disk_gb: int = 40,
    volume_gb: int = 60,
    dry_run: bool = False,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """
    End-to-end RunPod OCT Stage 1 + Stage 2 runner with guaranteed `try / finally` pod deletion.
    """
    t0 = time.time()
    # 1. Snapshot all pre-existing pods into `protected_pod_ids` so they can never be harmed.
    existing_pods = list_runpod_pods(runner=runner)
    protected_pod_ids = {str(p["id"]) for p in existing_pods if isinstance(p, dict) and p.get("id")}
    print(f"[RunPod] Protected pre-existing pods (untouchable): {sorted(protected_pod_ids)}", flush=True)

    # 2. Build and verify the secret-free upload bundle before spending any GPU time.
    download_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = download_dir / f"{run_id}_seed{seed}_upload_bundle.tar.gz"
    bundle_info = build_upload_bundle(run_id=run_id, storage_root=storage_root, bundle_path=bundle_path)
    print(f"[RunPod] Built secret-free bundle: {json.dumps(bundle_info)}", flush=True)

    run_cfg = get_run_config(run_id)
    remote_script = render_remote_train_script(
        run_id=run_id,
        seed=seed,
        git_ref=git_ref,
        student_model_id=str(run_cfg["student_model_id"]),
    )
    remote_script_path = download_dir / f"{run_id}_seed{seed}_remote_train.sh"
    remote_script_path.write_text(remote_script, encoding="utf-8", newline="\n")

    if dry_run:
        return {
            "dry_run": True,
            "protected_pod_ids": sorted(protected_pod_ids),
            "bundle_info": bundle_info,
            "remote_script_path": str(remote_script_path),
        }

    # 3. Provision fresh Secure Cloud pod and immediately protect cleanup with `try / finally`.
    pod_info = create_pod_with_fallback(
        pod_name=pod_name,
        gpu_ids=gpu_ids,
        image=image,
        container_disk_gb=container_disk_gb,
        volume_gb=volume_gb,
        protected_pod_ids=protected_pod_ids,
        runner=runner,
    )
    pod_id = str(pod_info["id"])
    output_tar_local = download_dir / f"{run_id}_seed{seed}_runpod_outputs.tar.gz"
    verified_members: list[str] = []

    # Ensure SIGTERM raises SystemExit so the `finally:` block still deletes the pod immediately.
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        raise SystemExit(143)
    signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        # Refresh pod metadata to obtain exact SSH IP, port, and key path.
        get_proc = runner(
            ["runpodctl", "pod", "get", pod_id, "-o", "json"],
            capture_output=True,
            text=True,
            check=False,
        )
        if get_proc.returncode != 0:
            raise RuntimeError(f"runpodctl pod get {pod_id} failed: {get_proc.stderr or get_proc.stdout}")
        details = _extract_json_payload(get_proc.stdout)
        ssh_info = details.get("ssh") or {}
        ip = str(ssh_info["ip"])
        port = int(ssh_info["port"])
        ssh_key = str((ssh_info.get("ssh_key") or {}).get("path") or (Path.home() / ".runpod" / "ssh" / "runpodctl-ssh-key"))
        if not Path(ssh_key).exists():
            raise FileNotFoundError(f"RunPod SSH private key not found at {ssh_key}")

        with tempfile.TemporaryDirectory() as kh_dir:
            kh_path = Path(kh_dir) / "known_hosts"
            kh_path.write_text("", encoding="utf-8")

            print(f"[RunPod] Connecting to root@{ip}:{port} (pod={pod_id})...", flush=True)
            _wait_for_ssh_ready(ssh_key, kh_path, ip, port, runner=runner)

            # Upload data bundle & remote script cleanly via SCP.
            for local_f, remote_f in (
                (bundle_path, "/workspace/upload_bundle.tar.gz"),
                (remote_script_path, "/workspace/remote_train.sh"),
            ):
                scp_up = runner(
                    ["scp", *_scp_base_args(ssh_key, kh_path, port), str(local_f), f"root@{ip}:{remote_f}"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if scp_up.returncode != 0:
                    raise RuntimeError(f"SCP upload failed for {local_f}: {scp_up.stderr or scp_up.stdout}")

            # Stream remote Stage 1 + Stage 2 training live to stdout/stderr (no silent buffering).
            print(f"[RunPod] Launching Stage 1 + Stage 2 OCT training on pod {pod_id}...", flush=True)
            train_proc = runner(
                [
                    "ssh",
                    *_ssh_base_args(ssh_key, kh_path, port),
                    f"root@{ip}",
                    "chmod +x /workspace/remote_train.sh && bash /workspace/remote_train.sh",
                ],
                check=False,
            )
            if train_proc.returncode != 0:
                raise RuntimeError(f"Remote training script failed with exit code {train_proc.returncode}")

            # Download final adapters + introspection cache + live telemetry + logs.
            print(f"[RunPod] Downloading trained outputs -> {output_tar_local}...", flush=True)
            scp_down = runner(
                [
                    "scp",
                    *_scp_base_args(ssh_key, kh_path, port),
                    f"root@{ip}:/workspace/oct_outputs.tar.gz",
                    str(output_tar_local),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if scp_down.returncode != 0:
                raise RuntimeError(f"SCP download failed: {scp_down.stderr or scp_down.stdout}")

            verified_members = verify_downloaded_outputs(output_tar_local, run_id=run_id, seed=seed)
            print(
                f"[RunPod] Verified downloaded archive ({output_tar_local.stat().st_size / (1024**2):.1f} MiB, "
                f"{len(verified_members)} files).",
                flush=True,
            )
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        print(f"[RunPod] Entering guaranteed cleanup: deleting pod {pod_id}...", flush=True)
        delete_pod_verified(pod_id, protected_pod_ids=protected_pod_ids, runner=runner)

    elapsed_min = round((time.time() - t0) / 60.0, 2)
    cost_hr = float(pod_info.get("costPerHr") or 0.0)
    summary = {
        "pod_id": pod_id,
        "pod_deleted_verified": True,
        "gpu_id": pod_info.get("gpuId"),
        "cost_per_hr": cost_hr,
        "elapsed_minutes": elapsed_min,
        "estimated_gpu_cost_usd": round(cost_hr * (elapsed_min / 60.0), 3),
        "output_tar_local": str(output_tar_local),
        "verified_member_count": len(verified_members),
        "bundle_info": bundle_info,
    }
    summary_path = download_dir / f"{run_id}_seed{seed}_runpod_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[RunPod] Run complete & pod deleted: {json.dumps(summary, indent=2)}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch, monitor, download, and unconditionally delete a RunPod GPU pod for OCT training."
    )
    parser.add_argument("--run-id", default="M1_oct")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--git-ref", default="main")
    parser.add_argument("--pod-name", default="pinkie-m1-oct-qwen4")
    parser.add_argument(
        "--gpu-ids",
        nargs="+",
        default=list(DEFAULT_GPU_FALLBACK_ORDER),
        help="Ordered GPU preference list on RunPod Secure Cloud.",
    )
    parser.add_argument("--image", default=DEFAULT_RUNPOD_IMAGE)
    parser.add_argument("--container-disk-gb", type=int, default=40)
    parser.add_argument("--volume-gb", type=int, default=60)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    paths = load_env_and_paths()
    download_dir = paths.storage_root / "runpod_downloads"
    res = run_remote_oct_training(
        run_id=args.run_id,
        seed=args.seed,
        git_ref=args.git_ref,
        gpu_ids=list(args.gpu_ids),
        pod_name=args.pod_name,
        storage_root=paths.storage_root,
        download_dir=download_dir,
        image=args.image,
        container_disk_gb=args.container_disk_gb,
        volume_gb=args.volume_gb,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
