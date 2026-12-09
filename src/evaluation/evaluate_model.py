# Project: CineNext AI — Team 39
# File: src/evaluation/evaluate_model.py
# Responsible Student: Quách Tú Mỹ
# Purpose: Fair full-catalog evaluation orchestrator across Popularity and neural models

import time
from typing import Any

import numpy as np
import torch

from src.data.pad_sequence import pad_sequence
from src.evaluation.compute_ranking_metrics import compute_ranking_metrics


def _sort_user_key(user_id: str | int) -> tuple[int, int, str]:
    """Order numeric user IDs deterministically before string IDs."""
    if isinstance(user_id, int) and not isinstance(user_id, bool):
        return (0, user_id, "")
    if isinstance(user_id, str) and user_id.isdigit():
        return (0, int(user_id), user_id)
    return (1, 0, str(user_id))


def _prepare_eval_cases(
    splits: dict[str, dict],
    num_items: int,
    split_name: str,
    pad_id: int,
) -> tuple[list[tuple[list[int], int, set[int]]], int, int]:
    """Build eligible evaluation cases and exclusion masks for 'val' or 'test'."""
    eval_cases: list[tuple[list[int], int, set[int]]] = []
    excluded_unseen_users = 0
    total_users = len(splits)

    for uid in sorted(splits.keys(), key=_sort_user_key):
        entry = splits[uid]
        target = entry[split_name]
        if target is None:
            excluded_unseen_users += 1
            continue

        target_id = int(target)
        train_hist = [int(item_id) for item_id in entry["train"]]
        if split_name == "val":
            input_history = train_hist
        else:
            val_item = entry["val"]
            input_history = train_hist + ([int(val_item)] if val_item is not None else [])

        mask_items = {int(pad_id)} | set(input_history)
        if not (1 <= target_id <= num_items):
            raise ValueError(
                f"Target item {target_id} for user {uid} out of range [1, {num_items}]"
            )
        if target_id in mask_items:
            raise ValueError(
                f"Leakage detected: target {target_id} for user {uid} is in masked history"
            )

        eval_cases.append((input_history, target_id, mask_items))

    return eval_cases, excluded_unseen_users, total_users


def evaluate_model(
    model: Any,
    splits: dict[str, dict],
    num_items: int,
    split_name: str,
    max_seq_len: int,
    device: str | torch.device = "cpu",
    top_k: int = 10,
    batch_size: int = 256,
    pad_id: int = 0,
) -> dict[str, Any]:
    """Evaluate Popularity or neural model on identical full-catalog leave-one-out splits."""
    if split_name not in {"val", "test"}:
        raise ValueError(f"split_name must be 'val' or 'test', got {split_name!r}")
    if num_items < 1:
        raise ValueError(f"num_items must be >= 1, got {num_items}")
    if max_seq_len < 1:
        raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len}")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    eval_cases, excluded_unseen_users, total_users = _prepare_eval_cases(
        splits=splits,
        num_items=num_items,
        split_name=split_name,
        pad_id=pad_id,
    )
    eligible_users = len(eval_cases)
    coverage_pct = float(100.0 * eligible_users / total_users) if total_users > 0 else 0.0

    if eligible_users == 0:
        return {
            "split": split_name,
            "hr10": 0.0,
            "ndcg10": 0.0,
            "eligible_users": 0,
            "excluded_unseen_users": excluded_unseen_users,
            "total_users": total_users,
            "coverage_pct": coverage_pct,
            "inference_ms_per_user": 0.0,
        }

    total_hr = 0.0
    total_ndcg = 0.0
    is_neural = hasattr(model, "predict_all")
    is_popularity = hasattr(model, "predict_scores")

    if not is_neural and not is_popularity:
        raise TypeError(
            f"Model {type(model).__name__} must expose predict_all() or predict_scores()"
        )

    eval_device = torch.device(device)
    if is_neural:
        model.eval()
        model.to(eval_device)
        if eval_device.type == "cuda":
            torch.cuda.synchronize(eval_device)

    t_start = time.perf_counter()

    if is_neural:
        with torch.no_grad():
            for start_idx in range(0, eligible_users, batch_size):
                batch_cases = eval_cases[start_idx : start_idx + batch_size]
                padded = [
                    pad_sequence(hist, max_seq_len, pad_id)
                    for hist, _, _ in batch_cases
                ]
                input_ids = torch.tensor(padded, dtype=torch.long, device=eval_device)  # (B, L)
                logits = model.predict_all(input_ids)  # (B, num_items + 1)
                scores_batch = logits.detach().cpu().numpy()

                if scores_batch.shape[1] != num_items + 1:
                    raise ValueError(
                        f"Expected catalog width {num_items + 1}, got {scores_batch.shape[1]}"
                    )

                for row_scores, (_, target_id, mask_items) in zip(scores_batch, batch_cases):
                    masked = np.array(row_scores, dtype=np.float64, copy=True)
                    masked[list(mask_items)] = -np.inf
                    hr, ndcg, _ = compute_ranking_metrics(masked, target_id, top_k=top_k)
                    total_hr += hr
                    total_ndcg += ndcg
        if eval_device.type == "cuda":
            torch.cuda.synchronize(eval_device)
    else:
        base_scores = np.asarray(model.predict_scores(), dtype=np.float64)
        if base_scores.shape != (num_items + 1,):
            raise ValueError(
                f"Expected popularity scores shape ({num_items + 1},), got {base_scores.shape}"
            )
        for _, target_id, mask_items in eval_cases:
            masked = np.array(base_scores, dtype=np.float64, copy=True)
            masked[list(mask_items)] = -np.inf
            hr, ndcg, _ = compute_ranking_metrics(masked, target_id, top_k=top_k)
            total_hr += hr
            total_ndcg += ndcg

    elapsed_sec = time.perf_counter() - t_start
    return {
        "split": split_name,
        "hr10": float(total_hr / eligible_users),
        "ndcg10": float(total_ndcg / eligible_users),
        "eligible_users": eligible_users,
        "excluded_unseen_users": excluded_unseen_users,
        "total_users": total_users,
        "coverage_pct": coverage_pct,
        "inference_ms_per_user": float((elapsed_sec * 1000.0) / eligible_users),
    }
