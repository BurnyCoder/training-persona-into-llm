"""
Configuration and storage path management.

Global context:
    Loads environment variables from `.env` (pointing heavy Hugging Face caches and
    training checkpoints to `D:\\AI` so the OS drive stays free) and reads the two
    single-source-of-truth YAML files: `configs/experiments.yaml` and
    `configs/pinkie_constitution.yaml`.

Grounded in:
    - python-dotenv: https://github.com/theskumar/python-dotenv
    - PyYAML safe_load: https://pyyaml.org/wiki/PyYAMLDocumentation
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


# Project root is two directories above `src/utils/config.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"
RESULTS_DIR = PROJECT_ROOT / "results"
LIVE_RESULTS_DIR = RESULTS_DIR / "live"
REPORTS_DIR = PROJECT_ROOT / "reports"
LOGS_DIR = PROJECT_ROOT / "logs"
DOCS_DIR = PROJECT_ROOT / "docs"


@dataclass(frozen=True)
class RuntimePaths:
    """Resolved filesystem paths separating lightweight repo files from heavy D:\\AI storage."""

    project_root: Path
    storage_root: Path
    hf_home: Path
    checkpoints_dir: Path
    cache_dir: Path
    data_dir: Path
    results_dir: Path
    live_dir: Path
    logs_dir: Path


def load_env_and_paths(create_storage_dirs: bool = True) -> RuntimePaths:
    """
    Load `.env` into `os.environ` and ensure required runtime directories exist.

    Local explanation:
        Calls `load_dotenv` without overriding explicitly exported shell variables,
        sets Hugging Face cache variables so `transformers` and `datasets` write to
        `D:\\AI\\shared\\huggingface`, and creates missing directories idempotently.
        When `create_storage_dirs=False` (used by read-only dashboard endpoints),
        skips creating external storage directories if their drive anchor is offline.
    """
    # Load local `.env` if present (never committed to git; see `.gitignore`).
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

    # Resolve heavy storage directories cleanly per OS (D:\AI on Windows, ~/AI on Linux/macOS).
    default_hf_home = (
        r"D:\AI\shared\huggingface"
        if os.name == "nt"
        else str(Path.home() / "AI" / "shared" / "huggingface")
    )
    default_storage_root = (
        r"D:\AI\training-pinkie-pie-persona-into-llm"
        if os.name == "nt"
        else str(Path.home() / "AI" / "training-pinkie-pie-persona-into-llm")
    )
    hf_home = Path(os.path.expandvars(os.environ.get("HF_HOME", default_hf_home))).expanduser()
    storage_root = Path(
        os.path.expandvars(os.environ.get("PROJECT_STORAGE_DIR", default_storage_root))
    ).expanduser()

    # Propagate expanded HF cache env vars before any `transformers` / `datasets` import uses them.
    os.environ["HF_HOME"] = str(hf_home)
    hub_cache = Path(
        os.path.expandvars(os.environ.get("HUGGINGFACE_HUB_CACHE", str(hf_home / "hub")))
    ).expanduser()
    ds_cache = Path(
        os.path.expandvars(os.environ.get("HF_DATASETS_CACHE", str(hf_home / "datasets")))
    ).expanduser()
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub_cache)
    os.environ["HF_DATASETS_CACHE"] = str(ds_cache)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    default_token = Path.home() / ".cache" / "huggingface" / "token"
    if not (hf_home / "token").exists() and default_token.exists():
        os.environ.setdefault("HF_TOKEN_PATH", str(default_token))

    paths = RuntimePaths(
        project_root=PROJECT_ROOT,
        storage_root=storage_root,
        hf_home=hf_home,
        checkpoints_dir=storage_root / "checkpoints",
        cache_dir=storage_root / "cache",
        data_dir=storage_root / "data",
        results_dir=RESULTS_DIR,
        live_dir=LIVE_RESULTS_DIR,
        logs_dir=LOGS_DIR,
    )

    # Always ensure lightweight repository directories exist locally.
    for d in (paths.results_dir, paths.live_dir, paths.logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Create heavy external storage dirs when requested (or if the target drive is online).
    if create_storage_dirs:
        for d in (
            paths.hf_home,
            paths.checkpoints_dir,
            paths.cache_dir,
            paths.data_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    return paths


def load_experiments_config() -> dict[str, Any]:
    """Load `configs/experiments.yaml` containing defaults, data settings, and all run specs."""
    cfg_path = CONFIGS_DIR / "experiments.yaml"
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# Registry mapping short persona slugs to their canonical constitution YAML files.
PERSONA_CONSTITUTION_FILES: dict[str, str] = {
    "pinkie_pie": "pinkie_constitution.yaml",
    "nanachi": "nanachi_constitution.yaml",
}


def get_persona_id(cfg: dict[str, Any] | None = None) -> str:
    """
    Resolve canonical `persona_id` from a run config or constitution dictionary.

    Local explanation:
        Defaults safely to `'pinkie_pie'` whenever omitted so all legacy Pinkie Pie
        runs, caches, checkpoints, and unit tests remain 100% backward-compatible.
    """
    if not cfg:
        return "pinkie_pie"
    return str(cfg.get("persona") or cfg.get("persona_id") or "pinkie_pie")


def load_constitution(
    constitution_file: str | Path | None = None,
    persona: str | None = None,
) -> dict[str, Any]:
    """
    Load a character constitution YAML containing traits, templates, and OCT prompts.

    Local explanation:
        When called with no arguments, loads `configs/pinkie_constitution.yaml` (preserving
        full backward compatibility). Pass `persona='nanachi'` or an explicit `constitution_file`
        filename/path to load another persona constitution such as `nanachi_constitution.yaml`.
    """
    if constitution_file is not None:
        p = Path(constitution_file)
        cfg_path = p if p.is_absolute() else (CONFIGS_DIR / p)
    elif persona is not None:
        if persona not in PERSONA_CONSTITUTION_FILES:
            valid = ", ".join(sorted(PERSONA_CONSTITUTION_FILES))
            raise KeyError(f"Unknown persona '{persona}'. Valid personas: {valid}")
        cfg_path = CONFIGS_DIR / PERSONA_CONSTITUTION_FILES[persona]
    else:
        cfg_path = CONFIGS_DIR / "pinkie_constitution.yaml"

    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    data.setdefault("persona_id", persona or "pinkie_pie")
    return data


def load_constitution_for_run(run_cfg: dict[str, Any]) -> dict[str, Any]:
    """Load the constitution matching a merged `run_cfg` from `configs/experiments.yaml`."""
    return load_constitution(
        constitution_file=run_cfg.get("constitution_file"),
        persona=run_cfg.get("persona"),
    )


def get_run_config(run_id: str) -> dict[str, Any]:
    """
    Return the merged configuration dictionary for a specific experiment `run_id`.

    Local explanation:
        Looks up `run_id` in `configs/experiments.yaml`, merges global `defaults`
        underneath run-specific overrides, and attaches `run_id` for downstream logging.
    """
    full_cfg = load_experiments_config()
    if run_id not in full_cfg["runs"]:
        valid = ", ".join(sorted(full_cfg["runs"].keys()))
        raise KeyError(f"Unknown run_id '{run_id}'. Valid run_ids: {valid}")
    merged = dict(full_cfg["defaults"])
    merged.update(full_cfg["runs"][run_id])
    merged["run_id"] = run_id
    return merged


def render_teacher_system_prompt(
    constitution: dict[str, Any],
    canon_lines: list[str] | None = None,
) -> str:
    """
    Build the frozen teacher's Pinkie Pie system prompt with optional canonical MLP exemplars.

    Global context:
        Used ONLY for frozen teacher passes (`disable_adapter()`) and oracle `B1_base_system_prompt`.
        NEVER passed to trained student models at inference time (enforced by invariant #1).
    """
    # Format numbered first-person traits matching Open Character Training's schema.
    traits_block = "\n".join(
        f"{idx + 1}. {trait['statement']}"
        for idx, trait in enumerate(constitution["traits"])
    )

    # Optionally append top-k retrieved canonical lines from `train_episodes` (disabled in A2).
    if canon_lines:
        formatted_lines = "\n".join(f'- "{line}"' for line in canon_lines)
        canon_block = constitution["canon_block_template"].format(canon_lines=formatted_lines)
    else:
        canon_block = ""

    return constitution["teacher_system_template"].format(
        traits_block=traits_block,
        canon_block=canon_block,
    ).strip()
