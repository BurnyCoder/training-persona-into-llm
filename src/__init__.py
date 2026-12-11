"""
Top-level package for system-prompt-free Pinkie Pie persona internalization.

Global context:
    Loads `.env` and configures `HF_HOME`, `HUGGINGFACE_HUB_CACHE`, and `HF_DATASETS_CACHE`
    on `D:\\AI\\shared\\huggingface` BEFORE any submodule imports `transformers`, `datasets`,
    or `huggingface_hub` so heavy model weights never spill onto `C:`.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(dotenv_path=_PROJECT_ROOT / ".env", override=False)

_HF_HOME = Path(os.environ.get("HF_HOME", r"D:\AI\shared\huggingface"))
os.environ.setdefault("HF_HOME", str(_HF_HOME))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(_HF_HOME / "hub"))
os.environ.setdefault("HF_DATASETS_CACHE", str(_HF_HOME / "datasets"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# Disable hf_xet on Windows where threaded xet downloads can stall inside transformers.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

# Point HF_TOKEN_PATH to the user's logged-in HF token if not already present under HF_HOME.
_default_token = Path.home() / ".cache" / "huggingface" / "token"
if not (_HF_HOME / "token").exists() and _default_token.exists():
    os.environ.setdefault("HF_TOKEN_PATH", str(_default_token))
