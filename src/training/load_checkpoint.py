# Project: CineNext AI — Team 39
# File: src/training/load_checkpoint.py
# Responsible Student: Hoàng Ngọc So
# Purpose: Load standardized neural model checkpoints with CPU-portable default

from pathlib import Path
from typing import Any

import torch

_REQUIRED_KEYS = (
    "model_name",
    "model_state_dict",
    "config",
    "num_items",
    "pad_id",
    "seed",
    "best_epoch",
    "best_val_ndcg10",
    "best_val_hr10",
)


def load_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load and validate a standardized PyTorch checkpoint dictionary."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Expected checkpoint dict in {ckpt_path}, got {type(checkpoint).__name__}")

    missing = [key for key in _REQUIRED_KEYS if key not in checkpoint]
    if missing:
        raise KeyError(f"Checkpoint {ckpt_path} is missing required keys: {missing}")

    return checkpoint
