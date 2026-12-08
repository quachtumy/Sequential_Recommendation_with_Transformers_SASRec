# Project: CineNext AI — Team 39
# File: src/data/build_sequences.py
# Owner: @data
# Responsible Student: Quách Tú Mỹ
# Purpose: Sort interactions chronologically and build per-user movie sequences

import pandas as pd

_REQUIRED_COLUMNS = {"user_id", "movie_id", "timestamp"}


def build_sequences(
    ratings_df: pd.DataFrame,
    min_interactions: int = 3,
) -> dict[int, list[int]]:
    """Sort interactions chronologically and return {raw_user_id: [raw_movie_id, ...]}."""
    if min_interactions < 1:
        raise ValueError(f"min_interactions must be >= 1, got {min_interactions}")

    missing_cols = _REQUIRED_COLUMNS - set(ratings_df.columns)
    if missing_cols:
        raise ValueError(f"ratings_df is missing required columns: {sorted(missing_cols)}")

    if ratings_df.empty:
        return {}

    sorted_df = ratings_df.sort_values(
        by=["user_id", "timestamp", "movie_id"],
        ascending=True,
        kind="mergesort",
    )

    sequences: dict[int, list[int]] = {}
    for raw_user_id, group in sorted_df.groupby("user_id", sort=True):
        movie_ids = [int(mid) for mid in group["movie_id"].tolist()]
        if len(movie_ids) >= min_interactions:
            sequences[int(raw_user_id)] = movie_ids

    return sequences
