"""
Single-command cross-platform workflow runner (`scripts/manage.py`).

Global context:
    Consolidates the repeated multi-step setup, adapter download, Chat Studio, Terminal REPL,
    data preparation, formal evaluation, training, RunPod, testing, and reporting commands
    documented in `README.md` into concise one-command workflows that behave identically across
    Windows PowerShell (`scripts/win_run.ps1`) and Arch Linux AMD ROCm (`scripts/arch_rocm.sh`,
    callable from bash, zsh, or fish).

    All child commands execute directly via `sys.executable` inside the active `.venv` (never
    invoking `uv sync`), keeping Arch Linux ROCm PyTorch wheels intact while honoring `.env`
    overrides (`HF_HOME`, `PROJECT_STORAGE_DIR`, `QUANTIZE_4BIT`, `HIP_VISIBLE_DEVICES`, etc.).

Grounded in:
    - Python subprocess & argparse stdlib: https://docs.python.org/3/library/subprocess.html
    - Hugging Face CLI `hf download`: https://huggingface.co/docs/huggingface_hub/en/guides/cli
    - PyTorch ROCm HIP env vars: https://pytorch.org/docs/stable/notes/hip.html
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass(frozen=True)
class AdapterSpec:
    """Published or deterministic Hugging Face LoRA adapter target."""

    alias: str
    model_key: str
    repo_id: str
    persona: str
    base_label: str
    live_on_hf: bool = True


# Single source of truth for downloadable Stage 1+2 LoRA adapters (matches README.md & HF collection).
ADAPTERS: tuple[AdapterSpec, ...] = (
    AdapterSpec(
        alias="nanachi",
        model_key="M1_oct_nanachi_seed42",
        repo_id="BurnyCoder/nanachi-qwen35-4b-m1-oct-nanachi-seed42",
        persona="Nanachi",
        base_label="Qwen/Qwen3.5-4B",
        live_on_hf=True,
    ),
    AdapterSpec(
        alias="nanachi-abliterated",
        model_key="M1_oct_nanachi_abliterated_seed42",
        repo_id="BurnyCoder/nanachi-qwen35-4b-m1-oct-nanachi-abliterated-seed42",
        persona="Nanachi (Abliterated)",
        base_label="DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark",
        live_on_hf=True,
    ),
    AdapterSpec(
        alias="pinkie",
        model_key="M1_oct_seed42",
        repo_id="BurnyCoder/pinkie-pie-qwen35-4b-m1-oct-seed42",
        persona="Pinkie Pie",
        base_label="Qwen/Qwen3.5-4B",
        live_on_hf=True,
    ),
    AdapterSpec(
        alias="pinkie-abliterated",
        model_key="M1_oct_abliterated_seed42",
        repo_id="BurnyCoder/pinkie-pie-qwen35-4b-m1-oct-abliterated-seed42",
        persona="Pinkie Pie (Abliterated)",
        base_label="DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark",
        live_on_hf=True,
    ),
)

ADAPTER_BY_ALIAS: dict[str, AdapterSpec] = {a.alias: a for a in ADAPTERS}
ADAPTER_BY_KEY: dict[str, AdapterSpec] = {a.model_key: a for a in ADAPTERS}

# Convenient short names accepted by `chat` in addition to exact checkpoint / baseline keys.
MODEL_ALIASES: dict[str, str] = {
    **{a.alias: a.model_key for a in ADAPTERS},
    "nanachi-stage1": "M1_oct_nanachi_seed42_stage1_dpo",
    "nanachi-abliterated-stage1": "M1_oct_nanachi_abliterated_seed42_stage1_dpo",
    "pinkie-stage1": "M1_oct_seed42_stage1_dpo",
    "pinkie-abliterated-stage1": "M1_oct_abliterated_seed42_stage1_dpo",
    "b1-nanachi": "B1_base_system_prompt_nanachi",
    "b1": "B1_base_system_prompt",
    "b0": "B0_base_unprompted",
}

RUNPOD_POD_NAMES: dict[str, str] = {
    "M1_oct": "pinkie-v2-oct",
    "M1_oct_abliterated": "pinkie-abliterated-oct",
    "M1_oct_nanachi": "nanachi-oct",
    "M1_oct_nanachi_abliterated": "nanachi-abliterated-oct",
}


@dataclass(frozen=True)
class StepCmd:
    """Single subprocess invocation inside a multi-step workflow plan."""

    label: str
    argv: tuple[str, ...]
    env_overrides: tuple[tuple[str, str | None], ...] = ()
    allow_failure: bool = False


def _default_storage_paths(posix: bool | None = None) -> tuple[str, str]:
    """Return OS-appropriate default `(hf_home, project_storage_dir)` strings."""
    use_posix = (os.name != "nt") if posix is None else posix
    if use_posix:
        home = str(Path.home())
        return (
            f"{home}/AI/shared/huggingface",
            f"{home}/AI/training-pinkie-pie-persona-into-llm",
        )
    if Path("D:\\").exists():
        return (
            r"D:\AI\shared\huggingface",
            r"D:\AI\training-pinkie-pie-persona-into-llm",
        )
    home = str(Path.home())
    return (
        rf"{home}\AI\shared\huggingface",
        rf"{home}\AI\training-pinkie-pie-persona-into-llm",
    )


def _load_dotenv_into_dict(env_path: Path) -> dict[str, str]:
    """Parse key=value pairs from `.env` cleanly using stdlib (no third-party import needed)."""
    parsed: dict[str, str] = {}
    if not env_path.exists():
        return parsed
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            parsed[key] = val
    return parsed


def resolve_runtime_dirs(repo_root: Path = REPO_ROOT) -> tuple[Path, Path]:
    """Resolve expanded `(hf_home, project_storage_dir)` honoring shell env -> `.env` -> OS defaults."""
    dotenv_vals = _load_dotenv_into_dict(repo_root / ".env")
    default_hf, default_proj = _default_storage_paths()
    raw_hf = os.environ.get("HF_HOME") or dotenv_vals.get("HF_HOME") or default_hf
    raw_proj = (
        os.environ.get("PROJECT_STORAGE_DIR")
        or dotenv_vals.get("PROJECT_STORAGE_DIR")
        or default_proj
    )
    hf_home = Path(os.path.expandvars(raw_hf)).expanduser()
    storage_root = Path(os.path.expandvars(raw_proj)).expanduser()
    return hf_home, storage_root


def resolve_hf_cli_cmd(python_exe: str = sys.executable) -> list[str]:
    """Locate the `.venv`-local `hf` CLI executable (falling back to `PATH` or Python module)."""
    bin_dir = Path(python_exe).resolve().parent
    for candidate in ("hf.exe", "hf") if os.name == "nt" else ("hf",):
        p = bin_dir / candidate
        if p.exists():
            return [str(p)]
    which_hf = shutil.which("hf")
    if which_hf:
        return [which_hf]
    return [python_exe, "-m", "huggingface_hub.cli.hf"]


def cpu_only_env_overrides() -> tuple[tuple[str, str | None], ...]:
    """Return OS-safe env overrides that hide all NVIDIA and AMD GPUs reliably."""
    if os.name == "nt":
        # Windows PowerShell/Win32 treats empty env strings as unset; `-1` reliably masks GPUs.
        return (
            ("CUDA_VISIBLE_DEVICES", "-1"),
            ("HIP_VISIBLE_DEVICES", "-1"),
            ("ROCR_VISIBLE_DEVICES", "-1"),
        )
    return (
        ("CUDA_VISIBLE_DEVICES", ""),
        ("HIP_VISIBLE_DEVICES", ""),
        ("ROCR_VISIBLE_DEVICES", ""),
    )


def resolve_adapter_targets(raw_targets: Sequence[str]) -> list[AdapterSpec]:
    """Resolve CLI adapter targets (`all`, `all-live`, aliases, or exact keys) without duplicates."""
    targets = list(raw_targets) if raw_targets else ["all"]
    selected: list[AdapterSpec] = []
    seen: set[str] = set()
    for raw in targets:
        tok = raw.strip()
        low = tok.lower()
        if low in ("all", "all-live"):
            candidates = [a for a in ADAPTERS if a.live_on_hf]
        elif low in ADAPTER_BY_ALIAS:
            candidates = [ADAPTER_BY_ALIAS[low]]
        elif tok in ADAPTER_BY_KEY:
            candidates = [ADAPTER_BY_KEY[tok]]
        else:
            valid = ", ".join(["all", *ADAPTER_BY_ALIAS.keys(), *ADAPTER_BY_KEY.keys()])
            raise ValueError(f"Unknown adapter '{tok}'. Valid options: {valid}")
        for spec in candidates:
            if spec.model_key not in seen:
                seen.add(spec.model_key)
                selected.append(spec)
    return selected


def resolve_model_key(raw_model: str | None) -> str | None:
    """Resolve a short alias (`nanachi`, `pinkie`, `b1-nanachi`, `b0`) or exact model key."""
    if raw_model is None:
        return None
    tok = raw_model.strip()
    if not tok:
        return None
    return MODEL_ALIASES.get(tok.lower(), tok)


def write_default_env(
    repo_root: Path = REPO_ROOT,
    hf_home: str | None = None,
    storage_dir: str | None = None,
    quantize_4bit: str = "1",
    use_hub_kernels: str | None = None,
    inference_batch_size: str | None = None,
    force: bool = False,
) -> tuple[Path, bool]:
    """
    Create heavy storage directories and write a clean `.env` file (idempotent unless `force=True`).

    Local explanation:
        Pre-creates `<storage_root>/checkpoints` and `<hf_home>` so Chat Studio immediately sees
        `storage_online=True` on brand-new Arch Linux or Windows clones without manual `mkdir`.
    """
    is_posix = os.name != "nt"
    def_hf, def_proj = _default_storage_paths(posix=is_posix)
    final_hf = Path(os.path.expandvars(hf_home or def_hf)).expanduser()
    final_proj = Path(os.path.expandvars(storage_dir or def_proj)).expanduser()

    final_hf.mkdir(parents=True, exist_ok=True)
    (final_proj / "checkpoints").mkdir(parents=True, exist_ok=True)

    env_path = repo_root / ".env"
    if env_path.exists() and not force:
        return env_path, False

    hub_kernels = use_hub_kernels if use_hub_kernels is not None else ("0" if is_posix else "1")
    batch_size = inference_batch_size if inference_batch_size is not None else ("32" if is_posix else "8")
    lines = [
        f"HF_HOME={final_hf}",
        f"HUGGINGFACE_HUB_CACHE={final_hf / 'hub'}",
        f"HF_DATASETS_CACHE={final_hf / 'datasets'}",
        "HF_HUB_DISABLE_SYMLINKS_WARNING=1",
        f"PROJECT_STORAGE_DIR={final_proj}",
        f"QUANTIZE_4BIT={quantize_4bit}",
        f"USE_HUB_KERNELS={hub_kernels}",
        f"INFERENCE_BATCH_SIZE={batch_size}",
        "DASHBOARD_HOST=127.0.0.1",
        "DASHBOARD_PORT=8765",
        "# Set QUANTIZE_4BIT=0 only for optional native BF16 (e.g. training a fresh BF16 LoRA on >=32 GB VRAM).",
        "# Optional (only needed when training M1_oct / M1_oct_nanachi from scratch with OpenRouter teacher):",
        "# OPENROUTER_API_KEY=sk-or-...",
    ]
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return env_path, True


def build_download_steps(
    targets: Sequence[str],
    repo_root: Path = REPO_ROOT,
    python_exe: str = sys.executable,
    force: bool = False,
) -> list[StepCmd]:
    """Build idempotent `hf download` steps for one or more published adapters."""
    hf_home, storage_root = resolve_runtime_dirs(repo_root)
    specs = resolve_adapter_targets(targets)
    hf_cmd = resolve_hf_cli_cmd(python_exe)
    steps: list[StepCmd] = []
    for spec in specs:
        dest_dir = storage_root / "checkpoints" / spec.model_key / "final_adapter"
        if not force and (dest_dir / "adapter_config.json").exists():
            print(f"[skip] Adapter already present: {spec.model_key} ({dest_dir})")
            continue
        steps.append(
            StepCmd(
                label=f"Download {spec.persona} adapter ({spec.model_key})",
                argv=(*hf_cmd, "download", spec.repo_id, "--local-dir", str(dest_dir)),
                env_overrides=(("HF_HOME", str(hf_home)),),
            )
        )
    return steps


def build_workflow_plan(
    args: argparse.Namespace,
    repo_root: Path = REPO_ROOT,
    python_exe: str = sys.executable,
) -> list[StepCmd]:
    """Translate any CLI subcommand into an ordered list of clean, explicit subprocess steps."""
    cmd = args.command
    py = python_exe
    cpu_env = cpu_only_env_overrides()

    if cmd == "gpus":
        probe = (
            "import torch; "
            "print('ROCm/HIP:', getattr(torch.version, 'hip', None), "
            "'| CUDA:', torch.version.cuda, '| Available:', torch.cuda.is_available(), "
            "'| Count:', torch.cuda.device_count()); "
            "[print(f'  [{i}]', torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())]"
        )
        return [
            StepCmd(
                label="List all PyTorch-visible GPUs (unfiltered)",
                argv=(py, "-c", probe),
                env_overrides=(
                    ("HIP_VISIBLE_DEVICES", None),
                    ("ROCR_VISIBLE_DEVICES", None),
                    ("CUDA_VISIBLE_DEVICES", None),
                ),
            )
        ]

    if cmd == "verify":
        steps: list[StepCmd] = []
        if not getattr(args, "skip_gpu", False):
            steps.extend(build_workflow_plan(argparse.Namespace(command="gpus"), repo_root, py))
            steps.append(
                StepCmd(
                    label="Verify pinned GPU Dev0",
                    argv=(
                        py,
                        "-c",
                        (
                            "import torch; "
                            "print('Pinned GPU:', torch.cuda.is_available(), "
                            "'| Count:', torch.cuda.device_count(), "
                            "'| Dev0:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
                        ),
                    ),
                )
            )
            steps.append(
                StepCmd(
                    label="Verify bitsandbytes 4-bit NF4 backend",
                    argv=(py, "-m", "bitsandbytes"),
                    allow_failure=True,
                )
            )
        steps.append(
            StepCmd(
                label="Run full CPU-only unit test suite",
                argv=(py, "-m", "pytest", "tests/"),
                env_overrides=cpu_env,
            )
        )
        steps.append(
            StepCmd(
                label="Regenerate all tables, figures, GIFs, and docs/data.json (CPU-only)",
                argv=(py, "-m", "src.reporting.build_all"),
                env_overrides=cpu_env,
            )
        )
        return steps

    if cmd == "test":
        extra = list(getattr(args, "extra_args", []) or [])
        return [
            StepCmd(
                label="Run CPU-only unit tests (GPU masked)",
                argv=(py, "-m", "pytest", "tests/", *extra),
                env_overrides=cpu_env,
            )
        ]

    if cmd == "reports":
        return [
            StepCmd(
                label="Regenerate all tables, figures, GIFs, and docs/data.json (CPU-only)",
                argv=(py, "-m", "src.reporting.build_all"),
                env_overrides=cpu_env,
            )
        ]

    if cmd == "download":
        return build_download_steps(
            targets=args.targets,
            repo_root=repo_root,
            python_exe=py,
            force=bool(getattr(args, "force", False)),
        )

    if cmd == "dashboard":
        steps = []
        if getattr(args, "download", None):
            steps.extend(
                build_download_steps(
                    targets=args.download,
                    repo_root=repo_root,
                    python_exe=py,
                )
            )
        steps.append(
            StepCmd(
                label=f"Launch Dashboard & Chat Studio at http://{args.host}:{args.port}/chat",
                argv=(
                    py,
                    "-m",
                    "src.pipeline",
                    "dashboard",
                    "--host",
                    str(args.host),
                    "--port",
                    str(args.port),
                ),
            )
        )
        return steps

    if cmd == "chat":
        extra = list(getattr(args, "extra_args", []) or [])
        if getattr(args, "list", False):
            return [
                StepCmd(
                    label="List discovered local adapters & baselines",
                    argv=(py, "-m", "src.pipeline", "chat", "--list", *extra),
                )
            ]
        model_key = resolve_model_key(getattr(args, "model", None))
        steps = []
        if (
            model_key in ADAPTER_BY_KEY
            and not getattr(args, "no_download", False)
            and ADAPTER_BY_KEY[model_key].live_on_hf
        ):
            steps.extend(build_download_steps([model_key], repo_root=repo_root, python_exe=py))
        chat_argv = [py, "-m", "src.pipeline", "chat"]
        if model_key:
            chat_argv.extend(["--model", model_key])
        chat_argv.extend(extra)
        steps.append(
            StepCmd(
                label=f"Start Terminal Chat REPL ({model_key or 'default model'})",
                argv=tuple(chat_argv),
            )
        )
        return steps

    if cmd == "prepare-data":
        return [
            StepCmd(
                label="Prepare leak-free Pinkie Pie corpus & prompt pools",
                argv=(py, "-m", "src.pipeline", "prepare-data", "--persona", "pinkie_pie"),
            ),
            StepCmd(
                label="Prepare leak-free Nanachi prompt pools",
                argv=(py, "-m", "src.pipeline", "prepare-data", "--persona", "nanachi"),
            ),
            StepCmd(
                label="Train episode-held-out dual stylometric classifiers",
                argv=(py, "-m", "src.pipeline", "train-stylometric-clf"),
            ),
        ]

    if cmd == "eval-nanachi":
        seed = str(args.seed)
        steps = []
        if not getattr(args, "no_download", False):
            dl_targets = ["nanachi", "nanachi-abliterated"] if args.include_abliterated else ["nanachi"]
            steps.extend(build_download_steps(dl_targets, repo_root=repo_root, python_exe=py))
        eval_runs = [
            ("B0_base_unprompted_nanachi", False),
            ("B1_base_system_prompt_nanachi", False),
            ("M1_oct_nanachi", True),
        ]
        if args.include_abliterated:
            eval_runs.extend(
                [
                    ("B0_base_unprompted_nanachi_abliterated", False),
                    ("B1_base_system_prompt_nanachi_abliterated", False),
                    ("M1_oct_nanachi_abliterated", True),
                ]
            )
        for run_id, with_cal in eval_runs:
            argv = [py, "-m", "src.pipeline", "eval", "--run-id", run_id, "--seed", seed]
            if with_cal:
                argv.append("--run-calibration-judge")
            steps.append(StepCmd(label=f"Evaluate {run_id} (seed {seed})", argv=tuple(argv)))
        if getattr(args, "publish", False):
            pub_runs = ["M1_oct_nanachi"] + (["M1_oct_nanachi_abliterated"] if args.include_abliterated else [])
            for run_id in pub_runs:
                steps.append(
                    StepCmd(
                        label=f"Publish {run_id} adapter + eval card to Hugging Face",
                        argv=(py, "-m", "src.pipeline", "publish-hf", "--run-id", run_id, "--seed", seed),
                    )
                )
        steps.append(
            StepCmd(
                label="Regenerate all tables, figures, and docs/data.json",
                argv=(py, "-m", "src.reporting.build_all"),
                env_overrides=cpu_env,
            )
        )
        return steps

    if cmd == "reproduce-pinkie":
        seed = str(args.seed)
        steps = []
        if not getattr(args, "skip_train", False):
            # Separate OS processes per stage prevent CUDA/ROCm caching-allocator fragmentation.
            steps.extend(
                [
                    StepCmd(
                        label=f"Train M1_oct Stage 1 DPO+0.5xNLL (seed {seed})",
                        argv=(py, "-m", "src.pipeline", "train", "--run-id", "M1_oct", "--seed", seed, "--stage", "stage1"),
                    ),
                    StepCmd(
                        label=f"Train M1_oct Stage 2 Introspective SFT (seed {seed})",
                        argv=(py, "-m", "src.pipeline", "train", "--run-id", "M1_oct", "--seed", seed, "--stage", "stage2"),
                    ),
                    StepCmd(
                        label=f"Train M2_opcd On-Policy Context Distillation (seed {seed})",
                        argv=(py, "-m", "src.pipeline", "train", "--run-id", "M2_opcd", "--seed", seed),
                    ),
                ]
            )
        steps.extend(
            [
                StepCmd(
                    label=f"Evaluate B0_base_unprompted (seed {seed})",
                    argv=(py, "-m", "src.pipeline", "eval", "--run-id", "B0_base_unprompted", "--seed", seed),
                ),
                StepCmd(
                    label=f"Evaluate B1_base_system_prompt (seed {seed})",
                    argv=(py, "-m", "src.pipeline", "eval", "--run-id", "B1_base_system_prompt", "--seed", seed),
                ),
                StepCmd(
                    label=f"Evaluate M1_oct with Gemma-4 calibration judge (seed {seed})",
                    argv=(py, "-m", "src.pipeline", "eval", "--run-id", "M1_oct", "--seed", seed, "--run-calibration-judge"),
                ),
                StepCmd(
                    label=f"Evaluate M2_opcd (seed {seed})",
                    argv=(py, "-m", "src.pipeline", "eval", "--run-id", "M2_opcd", "--seed", seed),
                ),
            ]
        )
        if getattr(args, "publish", False):
            for run_id in ("M1_oct", "M2_opcd"):
                steps.append(
                    StepCmd(
                        label=f"Publish {run_id} to Hugging Face",
                        argv=(py, "-m", "src.pipeline", "publish-hf", "--run-id", run_id, "--seed", seed),
                    )
                )
        steps.extend(
            [
                StepCmd(
                    label="Backfill head-to-head Gemma-4 pairwise matrix",
                    argv=(py, "-m", "src.pipeline", "backfill-pairwise"),
                ),
                StepCmd(
                    label="Regenerate all tables, figures, and docs/data.json",
                    argv=(py, "-m", "src.reporting.build_all"),
                    env_overrides=cpu_env,
                ),
            ]
        )
        return steps

    if cmd == "eval-pinkie-stage2-local":
        seed = str(args.seed)
        return [
            StepCmd(
                label=f"Finish local offline M1_oct Stage 2 SFT (seed {seed})",
                argv=(py, "-m", "src.pipeline", "train", "--run-id", "M1_oct", "--seed", seed, "--stage", "stage2"),
                env_overrides=(("HF_HUB_OFFLINE", "1"),),
            ),
            StepCmd(
                label=f"Evaluate B1_base_system_prompt (seed {seed})",
                argv=(py, "-m", "src.pipeline", "eval", "--run-id", "B1_base_system_prompt", "--seed", seed),
            ),
            StepCmd(
                label=f"Evaluate M1_oct with Gemma-4 calibration judge (seed {seed})",
                argv=(py, "-m", "src.pipeline", "eval", "--run-id", "M1_oct", "--seed", seed, "--run-calibration-judge"),
            ),
            StepCmd(
                label="Regenerate all tables, figures, and docs/data.json",
                argv=(py, "-m", "src.reporting.build_all"),
                env_overrides=cpu_env,
            ),
        ]

    if cmd == "runpod":
        run_id = args.run_id
        seed = str(args.seed)
        pod_name = args.pod_name or RUNPOD_POD_NAMES.get(run_id, f"{run_id.lower().replace('_', '-')}-oct")
        steps = []
        if not getattr(args, "skip_cache", False):
            steps.append(
                StepCmd(
                    label=f"Ensure Stage-1 OpenRouter DPO cache for {run_id}",
                    argv=(py, "-m", "src.pipeline", "prepare-dpo-cache", "--run-id", run_id),
                )
            )
        steps.append(
            StepCmd(
                label=f"Run self-cleaning RunPod OCT cloud runner for {run_id}",
                argv=(
                    py,
                    str(repo_root / "scripts" / "runpod_train_oct.py"),
                    "--run-id",
                    run_id,
                    "--seed",
                    seed,
                    "--pod-name",
                    pod_name,
                ),
            )
        )
        return steps

    if cmd == "pipeline":
        extra = list(getattr(args, "pipeline_args", []) or [])
        if not extra:
            raise ValueError("Pass a `src.pipeline` subcommand, e.g. `pipeline eval --run-id M1_oct`.")
        return [
            StepCmd(
                label=f"Run src.pipeline {' '.join(extra)}",
                argv=(py, "-m", "src.pipeline", *extra),
            )
        ]

    raise ValueError(f"Unsupported command: {cmd}")


def run_plan(steps: Sequence[StepCmd], dry_run: bool = False, cwd: Path = REPO_ROOT) -> int:
    """Execute each planned subprocess step sequentially with clear headers and env isolation."""
    if not steps:
        print("Nothing to run (all targets already up to date).")
        return 0
    for idx, step in enumerate(steps, start=1):
        env_note = (
            " ".join(f"{k}={'<unset>' if v is None else repr(v)}" for k, v in step.env_overrides)
            if step.env_overrides
            else ""
        )
        print(f"\n[{idx}/{len(steps)}] {step.label}")
        print(f"  $ {f'{env_note} ' if env_note else ''}{' '.join(step.argv)}")
        if dry_run:
            continue
        env = os.environ.copy()
        for k, v in step.env_overrides:
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
        rc = subprocess.run(list(step.argv), cwd=str(cwd), env=env, check=False).returncode
        if rc != 0:
            if step.allow_failure:
                print(f"  [warn] Step exited with code {rc} (non-fatal; continuing).")
            else:
                return rc
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI parser for `scripts/manage.py`."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--dry-run",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Print the exact commands that would run without executing them.",
    )
    parser = argparse.ArgumentParser(
        prog="manage.py",
        description="Single-command workflow runner for Pinkie Pie & Nanachi Persona LLM.",
        parents=[common],
    )
    parser.set_defaults(dry_run=False)
    sub = parser.add_subparsers(dest="command", required=True)

    p_env = sub.add_parser("setup-env", parents=[common], help="Create storage dirs and write OS-appropriate .env.")
    p_env.add_argument("--hf-home", default=None)
    p_env.add_argument("--storage-dir", default=None)
    p_env.add_argument("--quantize-4bit", default="1", choices=["0", "1"])
    p_env.add_argument("--use-hub-kernels", default=None, choices=["0", "1"])
    p_env.add_argument("--batch-size", default=None)
    p_env.add_argument("--force", action="store_true", help="Overwrite an existing .env file.")

    sub.add_parser("gpus", parents=[common], help="List all PyTorch-visible GPUs without visibility masks.")

    p_ver = sub.add_parser("verify", parents=[common], help="Verify GPU, bitsandbytes, CPU unit tests, and build_all.")
    p_ver.add_argument("--skip-gpu", action="store_true", help="Run CPU tests and build_all only.")

    p_dl = sub.add_parser("download", parents=[common], help="Download one or all published Hugging Face LoRA adapters.")
    p_dl.add_argument(
        "targets",
        nargs="*",
        default=["all"],
        help="Adapter aliases/keys (default: all -> all 4 live HF adapters).",
    )
    p_dl.add_argument("--force", action="store_true", help="Re-download even if already present.")

    p_dash = sub.add_parser("dashboard", parents=[common], help="Launch the local FastAPI Dashboard & Chat Studio (/chat).")
    p_dash.add_argument("--host", default="127.0.0.1")
    p_dash.add_argument("--port", type=int, default=8765)
    p_dash.add_argument(
        "--download",
        nargs="+",
        default=None,
        help="Optional adapter(s) to download before launching (e.g. --download all).",
    )

    p_chat = sub.add_parser("chat", parents=[common], help="Launch Terminal Chat REPL (auto-downloads live adapters).")
    p_chat.add_argument(
        "model",
        nargs="?",
        default=None,
        help="Alias or exact key: nanachi, nanachi-abliterated, pinkie, pinkie-abliterated, b1-nanachi, b1, b0.",
    )
    p_chat.add_argument("--list", action="store_true", help="List available local checkpoints & baselines.")
    p_chat.add_argument("--no-download", action="store_true", help="Skip auto-downloading missing HF adapters.")

    sub.add_parser("prepare-data", parents=[common], help="Build Pinkie Pie & Nanachi datasets + stylometric classifiers.")

    p_en = sub.add_parser("eval-nanachi", parents=[common], help="Run all Nanachi (standard + abliterated) Gemma-4 evals + build_all.")
    p_en.add_argument("--seed", type=int, default=42)
    p_en.add_argument("--no-abliterated", dest="include_abliterated", action="store_false")
    p_en.set_defaults(include_abliterated=True)
    p_en.add_argument("--no-download", action="store_true")
    p_en.add_argument("--publish", action="store_true", help="Also publish updated eval cards to Hugging Face.")

    p_rp = sub.add_parser("reproduce-pinkie", parents=[common], help="Train & evaluate Pinkie Pie M1_oct + M2_opcd + pairwise + reports.")
    p_rp.add_argument("--seed", type=int, default=42)
    p_rp.add_argument("--skip-train", action="store_true", help="Run evaluations, pairwise, and build_all only.")
    p_rp.add_argument("--publish", action="store_true", help="Also publish adapters to Hugging Face.")

    p_loc = sub.add_parser("eval-pinkie-stage2-local", parents=[common], help="Finish local offline M1_oct Stage 2 SFT + evals.")
    p_loc.add_argument("--seed", type=int, default=42)

    p_pod = sub.add_parser("runpod", parents=[common], help="Prepare DPO cache + launch self-cleaning RunPod OCT training.")
    p_pod.add_argument(
        "run_id",
        choices=["M1_oct", "M1_oct_abliterated", "M1_oct_nanachi", "M1_oct_nanachi_abliterated"],
    )
    p_pod.add_argument("--seed", type=int, default=42)
    p_pod.add_argument("--pod-name", default=None)
    p_pod.add_argument("--skip-cache", action="store_true")

    sub.add_parser("test", parents=[common], help="Run full GPU-masked CPU unit test suite.")

    sub.add_parser("reports", parents=[common], help="Regenerate all tables, figures, GIFs, and docs/data.json (CPU-only).")

    sub.add_parser("pipeline", parents=[common], help="Forward any raw arguments to `python -m src.pipeline`.")

    return parser


def parse_cli(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI args while cleanly forwarding extra flags for `chat`, `test`, and `pipeline`."""
    parser = build_parser()
    args, unknown = parser.parse_known_args(argv)
    if unknown and unknown[0] == "--":
        unknown = unknown[1:]
    if args.command in ("chat", "test"):
        args.extra_args = unknown
    elif args.command == "pipeline":
        args.pipeline_args = unknown
    elif unknown:
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point executing the requested single-command workflow."""
    args = parse_cli(argv)

    if args.command == "setup-env":
        if args.dry_run:
            hf_home, storage_root = resolve_runtime_dirs()
            print(f"[dry-run] Would ensure {hf_home} and {storage_root / 'checkpoints'} and write {REPO_ROOT / '.env'}")
            return 0
        env_path, created = write_default_env(
            repo_root=REPO_ROOT,
            hf_home=args.hf_home,
            storage_dir=args.storage_dir,
            quantize_4bit=args.quantize_4bit,
            use_hub_kernels=args.use_hub_kernels,
            inference_batch_size=args.batch_size,
            force=bool(args.force),
        )
        status = "Wrote" if created else "Kept existing"
        print(f"{status} {env_path} (pass --force to overwrite).")
        return 0

    if args.command == "dashboard" and not args.dry_run:
        base_url = f"http://{args.host}:{args.port}/chat"
        print(f"Chat Studio URLs (open once server starts):")
        print(f"  All models:           {base_url}")
        for spec in ADAPTERS:
            print(f"  {spec.alias:<21s} {base_url}?model={spec.model_key}")

    steps = build_workflow_plan(args)
    return run_plan(steps, dry_run=bool(args.dry_run))


if __name__ == "__main__":
    raise SystemExit(main())
