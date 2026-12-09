# Project: CineNext AI — Team 39
# File: src/training/save_checkpoint.py
# Responsible Student: Hoàng Ngọc So
# Purpose: Save standardized CPU-portable neural model checkpoints (.pt)

from pathlib import Path
from typing import Any

import torch
from torch import nn


def save_checkpoint(
    path: str | Path,
    model_name: str,
    model: nn.Module,
    config: dict[str, Any],
    num_items: int,
    seed: int,
    best_epoch: int,
    best_val_ndcg10: float,
    best_val_hr10: float,
    pad_id: int = 0,
) -> Path:
    """Save a standardized CPU-portable PyTorch checkpoint matching docs/ARCHITECTURE.md."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    state_dict_cpu = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    payload = {
        "model_name": str(model_name),
        "model_state_dict": state_dict_cpu,
        "config": dict(config),
        "num_items": int(num_items),
        "pad_id": int(pad_id),
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_ndcg10": float(best_val_ndcg10),
        "best_val_hr10": float(best_val_hr10),
    }

    tmp_path = out_path.with_suffix(f"{out_path.suffix}.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(out_path)
    return out_path
