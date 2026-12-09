# Project: CineNext AI — Team 39
# File: src/training/train_epoch.py
# Responsible Student: Hoàng Ngọc So
# Purpose: Single training epoch runner with optional CUDA AMP and memory tracking

from collections.abc import Callable
import time

import torch
from torch import nn
from torch.utils.data import DataLoader


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, int], torch.Tensor],
    device: str | torch.device,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = False,
    pad_id: int = 0,
) -> dict[str, float | int]:
    """Run one training epoch using injected loss_fn and return loss, timing, and GPU memory."""
    torch_device = torch.device(device)
    amp_enabled = bool(use_amp and torch_device.type == "cuda")
    active_scaler = scaler
    if amp_enabled and active_scaler is None:
        active_scaler = torch.amp.GradScaler("cuda", enabled=True)

    model.train()
    if torch_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(torch_device)
        torch.cuda.synchronize(torch_device)

    start_time = time.perf_counter()
    total_loss = 0.0
    num_batches = 0

    for batch in dataloader:
        non_blocking = torch_device.type == "cuda"
        input_ids = batch["input_ids"].to(torch_device, non_blocking=non_blocking)  # (B, L)
        pos_ids = batch["pos_ids"].to(torch_device, non_blocking=non_blocking)      # (B, L)
        neg_ids = batch["neg_ids"].to(torch_device, non_blocking=non_blocking)      # (B, L)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            seq_repr = model(input_ids)                        # (B, L, D)
            pos_logits = model.score_items(seq_repr, pos_ids)  # (B, L)
            neg_logits = model.score_items(seq_repr, neg_ids)  # (B, L)
            loss = loss_fn(pos_logits, neg_logits, pos_ids, pad_id)

        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss encountered: {loss.item()}")

        if active_scaler is not None and active_scaler.is_enabled():
            active_scaler.scale(loss).backward()
            active_scaler.step(optimizer)
            active_scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += float(loss.detach().item())
        num_batches += 1

    gpu_mem_mb = 0.0
    if torch_device.type == "cuda":
        torch.cuda.synchronize(torch_device)
        gpu_mem_mb = float(torch.cuda.max_memory_allocated(torch_device) / (1024 ** 2))

    epoch_sec = float(time.perf_counter() - start_time)
    avg_loss = float(total_loss / num_batches) if num_batches > 0 else 0.0
    return {
        "train_loss": avg_loss,
        "num_batches": num_batches,
        "epoch_sec": epoch_sec,
        "gpu_mem_mb": gpu_mem_mb,
    }
