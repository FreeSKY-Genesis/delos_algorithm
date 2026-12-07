"""Small shared utilities: seeding, devices and JSON output."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA)."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover - torch is required for training
        pass


def resolve_device(requested: str = "cuda") -> str:
    """Return 'cuda' when requested and available, otherwise 'cpu'."""
    try:
        import torch

        if str(requested).startswith("cuda") and torch.cuda.is_available():
            return str(requested)
    except ImportError:  # pragma: no cover
        pass
    return "cpu"


def write_json(path, payload: Any) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    return output


__all__ = ["set_seed", "resolve_device", "write_json"]
