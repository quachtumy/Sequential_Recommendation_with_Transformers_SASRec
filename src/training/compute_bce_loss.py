# Project: CineNext AI — Team 39
# File: src/training/compute_bce_loss.py
# Responsible Student: Hoàng Ngọc So
# Purpose: Masked sampled BCEWithLogitsLoss with zero-valid-token guard

import torch
import torch.nn.functional as F


def compute_bce_loss(
    pos_logits: torch.Tensor,
    neg_logits: torch.Tensor,
    pos_ids: torch.Tensor,
    pad_id: int = 0,
) -> torch.Tensor:
    """Compute sampled binary cross-entropy loss over non-padding positions (pos_ids != pad_id).

    Args:
        pos_logits: Positive item logits of shape (B, L).
        neg_logits: Negative item logits of shape (B, L).
        pos_ids: Target item IDs of shape (B, L) where pad_id marks padded positions.
        pad_id: Padding token ID excluded from loss computation (default: 0).

    Returns:
        Scalar loss tensor; returns zero (never NaN) when no valid positions exist.
    """
    if pos_logits.shape != neg_logits.shape or pos_logits.shape != pos_ids.shape:
        raise ValueError(
            "Shape mismatch among pos_logits, neg_logits, and pos_ids: "
            f"{tuple(pos_logits.shape)}, {tuple(neg_logits.shape)}, {tuple(pos_ids.shape)}"
        )

    valid_mask = pos_ids != pad_id
    if not bool(valid_mask.any().item()):
        # Keep autograd connectivity on the target device/dtype without producing NaN.
        return (pos_logits.float().sum() + neg_logits.float().sum()) * 0.0

    pos_valid = pos_logits[valid_mask]
    neg_valid = neg_logits[valid_mask]
    all_logits = torch.cat([pos_valid, neg_valid], dim=0)
    all_targets = torch.cat(
        [torch.ones_like(pos_valid), torch.zeros_like(neg_valid)],
        dim=0,
    )
    return F.binary_cross_entropy_with_logits(all_logits, all_targets)
