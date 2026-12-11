"""
Deterministic random seeding utilities for reproducible ML experiments.

Global context:
    Ensures every data split, sampling run, LoRA initialization, and bootstrap test
    is reproducible across runs and multi-seed sensitivity sweeps (`seeds: 42, 137, 2026`).

Grounded in:
    - PyTorch reproducibility guide: https://pytorch.org/docs/stable/notes/randomness.html
"""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int) -> None:
    """
    Seed Python stdlib, NumPy, and PyTorch (CPU + CUDA) deterministically.

    Local explanation:
        Sets `PYTHONHASHSEED`, `random.seed`, `np.random.seed`, and—if PyTorch is
        installed and importable—`torch.manual_seed` and `torch.cuda.manual_seed_all`.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    # Import torch lazily so lightweight pure-Python unit tests run without GPU init.
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
