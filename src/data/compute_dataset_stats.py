# Project: CineNext AI — Team 39
# File: src/data/compute_dataset_stats.py
# Owner: @data
# Responsible Student: Quách Tú Mỹ
# Purpose: Compute dataset, split, coverage, and training popularity statistics

from collections import Counter

import numpy as np
import pandas as pd


def _summarize_lengths(lengths: list[int]) -> dict[str, int | float]:
    """Compute min, median, mean, p90, and max for a list of sequence lengths."""
    if not lengths:
        return {"min": 0, "median": 0.0, "mean": 0.0, "p90": 0.0, "max": 0}
    arr = np.asarray(lengths, dtype=np.int64)
    return {
        "min": int(np.min(arr)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "p90": float(np.percentile(arr, 90)),
        "max": int(np.max(arr)),
    }


def compute_dataset_stats(
    raw_ratings_count: int,
    clean_ratings_count: int,
    splits: dict[str, dict],
    item_mapping: dict,
    movies_df: pd.DataFrame,
) -> dict:
    """Compute JSON-serializable dataset, coverage, and training popularity stats."""
    num_users = int(len(splits))
    num_items = int(item_mapping["num_items"])
    pad_id = int(item_mapping.get("pad_id", 0))

    train_lengths: list[int] = []
    total_lengths: list[int] = []
    train_counts: Counter[int] = Counter()
    eligible_val_users = 0
    eligible_test_users = 0

    for entry in splits.values():
        train_seq = entry["train"]
        train_len = len(train_seq)
        train_lengths.append(train_len)
        # Leave-one-out holds out 1 validation + 1 test interaction per user.
        total_lengths.append(train_len + 2)
        train_counts.update(train_seq)
        if entry["val"] is not None:
            eligible_val_users += 1
        if entry["test"] is not None:
            eligible_test_users += 1

    train_interactions_count = int(sum(train_lengths))
    matrix_cells = num_users * num_items
    density = float(train_interactions_count / matrix_cells) if matrix_cells > 0 else 0.0
    sparsity = float(1.0 - density) if matrix_cells > 0 else 0.0

    excluded_val_unseen = int(num_users - eligible_val_users)
    excluded_test_unseen = int(num_users - eligible_test_users)
    val_coverage_pct = float(100.0 * eligible_val_users / num_users) if num_users > 0 else 0.0
    test_coverage_pct = float(100.0 * eligible_test_users / num_users) if num_users > 0 else 0.0

    movie_lookup: dict[int, tuple[str, str]] = {}
    if not movies_df.empty:
        for row in movies_df.itertuples(index=False):
            movie_lookup[int(row.movie_id)] = (str(row.title), str(row.genres))

    id_to_raw = item_mapping["id_to_raw"]
    sorted_top_items = sorted(train_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    top_10_train_movies = []
    for item_id, count in sorted_top_items:
        raw_movie_id = int(id_to_raw[str(item_id)])
        title, genres = movie_lookup.get(raw_movie_id, ("", ""))
        top_10_train_movies.append(
            {
                "item_id": int(item_id),
                "raw_movie_id": raw_movie_id,
                "title": title,
                "genres": genres,
                "train_count": int(count),
            }
        )

    return {
        "raw_ratings_count": int(raw_ratings_count),
        "clean_interactions_count": int(clean_ratings_count),
        "duplicates_removed": int(raw_ratings_count - clean_ratings_count),
        "num_users": num_users,
        "num_items": num_items,
        "pad_id": pad_id,
        "train_interactions_count": train_interactions_count,
        "density": density,
        "sparsity": sparsity,
        "train_seq_len_stats": _summarize_lengths(train_lengths),
        "total_seq_len_stats": _summarize_lengths(total_lengths),
        "eligible_val_users": int(eligible_val_users),
        "excluded_val_unseen": excluded_val_unseen,
        "val_coverage_pct": val_coverage_pct,
        "eligible_test_users": int(eligible_test_users),
        "excluded_test_unseen": excluded_test_unseen,
        "test_coverage_pct": test_coverage_pct,
        "top_10_train_movies": top_10_train_movies,
    }
