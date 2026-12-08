# Project: CineNext AI — Team 39
# File: src/data/load_movielens.py
# Owner: @data
# Responsible Student: Quách Tú Mỹ
# Purpose: Load, validate, and deduplicate MovieLens 1M ratings and movies

from pathlib import Path

import pandas as pd

_RATINGS_COLUMNS = ["user_id", "movie_id", "rating", "timestamp"]
_MOVIES_COLUMNS = ["movie_id", "title", "genres"]


def _validate_integer_column(df: pd.DataFrame, col: str) -> None:
    """Validate that a DataFrame column contains non-null integer values."""
    if df[col].isna().any():
        raise ValueError(f"Column '{col}' contains null values.")
    if pd.api.types.is_bool_dtype(df[col]) or not pd.api.types.is_integer_dtype(df[col]):
        raise ValueError(f"Column '{col}' must contain integer values.")


def load_movielens(raw_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Load MovieLens 1M ratings.dat and movies.dat, validate fields, and deduplicate.

    Returns (ratings_df, movies_df, raw_ratings_count) where repeated
    (user_id, movie_id) interactions keep only the earliest chronological entry.
    """
    raw_path = Path(raw_dir)
    ratings_path = raw_path / "ratings.dat"
    movies_path = raw_path / "movies.dat"

    if not ratings_path.is_file():
        raise FileNotFoundError(f"Missing ratings file: {ratings_path}")
    if not movies_path.is_file():
        raise FileNotFoundError(f"Missing movies file: {movies_path}")

    ratings_df = pd.read_csv(
        ratings_path,
        sep="::",
        engine="python",
        header=None,
        names=_RATINGS_COLUMNS,
    )
    if list(ratings_df.columns) != _RATINGS_COLUMNS:
        raise ValueError(f"Unexpected ratings columns: {list(ratings_df.columns)}")

    for col in _RATINGS_COLUMNS:
        _validate_integer_column(ratings_df, col)
        ratings_df[col] = ratings_df[col].astype("int64")

    if (ratings_df["user_id"] <= 0).any():
        raise ValueError("ratings.dat contains non-positive user_id values.")
    if (ratings_df["movie_id"] <= 0).any():
        raise ValueError("ratings.dat contains non-positive movie_id values.")
    if ((ratings_df["rating"] < 1) | (ratings_df["rating"] > 5)).any():
        raise ValueError("ratings.dat contains rating values outside [1, 5].")

    raw_ratings_count = int(len(ratings_df))

    # Stable mergesort preserves original row order if timestamp and movie_id also tie.
    ratings_df = ratings_df.sort_values(
        by=["user_id", "timestamp", "movie_id"],
        ascending=True,
        kind="mergesort",
    )
    ratings_df = ratings_df.drop_duplicates(
        subset=["user_id", "movie_id"],
        keep="first",
    ).reset_index(drop=True)

    movies_df = pd.read_csv(
        movies_path,
        sep="::",
        engine="python",
        encoding="latin-1",
        header=None,
        names=_MOVIES_COLUMNS,
    )
    if list(movies_df.columns) != _MOVIES_COLUMNS:
        raise ValueError(f"Unexpected movies columns: {list(movies_df.columns)}")

    _validate_integer_column(movies_df, "movie_id")
    movies_df["movie_id"] = movies_df["movie_id"].astype("int64")
    if (movies_df["movie_id"] <= 0).any():
        raise ValueError("movies.dat contains non-positive movie_id values.")
    if movies_df["title"].isna().any() or movies_df["genres"].isna().any():
        raise ValueError("movies.dat contains null title or genres values.")

    movies_df["title"] = movies_df["title"].astype(str)
    movies_df["genres"] = movies_df["genres"].astype(str)
    movies_df = movies_df.reset_index(drop=True)

    return ratings_df, movies_df, raw_ratings_count
