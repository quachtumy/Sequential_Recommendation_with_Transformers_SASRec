# Project: CineNext AI — Team 39
# File: src/evaluation/compute_ranking_metrics.py
# Responsible Student: Quách Tú Mỹ
# Purpose: Exact HR@K and NDCG@K computation with deterministic ascending item_id tie-breaking

import math

import numpy as np


def compute_ranking_metrics(
    scores: np.ndarray,
    target_item: int,
    top_k: int = 10,
) -> tuple[float, float, int]:
    """Compute exact (HR@K, NDCG@K, 1-indexed rank) for a single target item.

    Ranking uses descending score order with deterministic tie-breaking by ascending
    item_id across valid catalog items 1..num_items (PAD_ID = 0 is never a candidate).
    """
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")

    score_arr = np.asarray(scores, dtype=np.float64)
    if score_arr.ndim != 1 or score_arr.size < 2:
        raise ValueError(
            f"scores must be a 1D array of length >= 2, got shape {score_arr.shape}"
        )
    if target_item < 1 or target_item >= score_arr.size:
        raise ValueError(
            f"target_item must be in [1, {score_arr.size - 1}], got {target_item}"
        )

    candidate_scores = score_arr[1:]
    if np.isnan(candidate_scores).any():
        raise ValueError("Candidate scores contain NaN values.")

    target_score = float(score_arr[target_item])
    if not np.isfinite(target_score):
        raise ValueError(
            f"Target item {target_item} has non-finite score {target_score}; "
            "it may have been masked out."
        )

    candidate_ids = np.arange(1, score_arr.size, dtype=np.int64)
    rank = (
        1
        + int(np.sum(candidate_scores > target_score))
        + int(np.sum((candidate_scores == target_score) & (candidate_ids < target_item)))
    )

    if rank <= top_k:
        return 1.0, float(1.0 / math.log2(rank + 1)), rank
    return 0.0, 0.0, rank
