# Project: CineNext AI — Team 39
# File: scripts/prepare_data.py
# Responsible Student: Quách Tú Mỹ
# Purpose: Orchestrate MovieLens 1M preprocessing and save processed artifacts

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.build_sequences import build_sequences
from src.data.compute_dataset_stats import compute_dataset_stats
from src.data.load_movielens import load_movielens
from src.data.split_leave_one_out import split_leave_one_out


def _build_movies_table(movies_df: pd.DataFrame, item_mapping: dict) -> pd.DataFrame:
    """Create training-mapped movies table ordered by item_id 1..num_items."""
    movie_lookup: dict[int, tuple[str, str]] = {
        int(row.movie_id): (str(row.title), str(row.genres))
        for row in movies_df.itertuples(index=False)
    }
    id_to_raw = item_mapping["id_to_raw"]
    rows = []
    for item_id in range(1, int(item_mapping["num_items"]) + 1):
        raw_movie_id = int(id_to_raw[str(item_id)])
        title, genres = movie_lookup.get(raw_movie_id, ("", ""))
        rows.append(
            {
                "item_id": item_id,
                "raw_movie_id": raw_movie_id,
                "title": title,
                "genres": genres,
            }
        )
    return pd.DataFrame(rows, columns=["item_id", "raw_movie_id", "title", "genres"])


def prepare_data(raw_dir: Path, processed_dir: Path, min_interactions: int = 3) -> dict:
    """Run MovieLens 1M preprocessing pipeline and write outputs to processed_dir."""
    ratings_df, movies_df, raw_ratings_count = load_movielens(raw_dir)
    raw_sequences = build_sequences(ratings_df, min_interactions=min_interactions)
    splits, item_mapping, user_mapping = split_leave_one_out(raw_sequences)
    stats = compute_dataset_stats(
        raw_ratings_count=raw_ratings_count,
        clean_ratings_count=len(ratings_df),
        splits=splits,
        item_mapping=item_mapping,
        movies_df=movies_df,
    )
    movies_table = _build_movies_table(movies_df, item_mapping)

    processed_dir.mkdir(parents=True, exist_ok=True)
    with open(processed_dir / "splits.json", "w", encoding="utf-8") as f:
        json.dump(splits, f)
    with open(processed_dir / "item_mapping.json", "w", encoding="utf-8") as f:
        json.dump(item_mapping, f)
    with open(processed_dir / "user_mapping.json", "w", encoding="utf-8") as f:
        json.dump(user_mapping, f)
    movies_table.to_csv(processed_dir / "movies.csv", index=False, encoding="utf-8")
    with open(processed_dir / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    return stats


def main() -> None:
    """Parse CLI arguments and prepare processed MovieLens 1M artifacts."""
    parser = argparse.ArgumentParser(description="Prepare MovieLens 1M leave-one-out data.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=REPO_ROOT / "data" / "raw" / "ml-1m",
        help="Directory containing raw ratings.dat and movies.dat (default: data/raw/ml-1m).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=REPO_ROOT / "data" / "processed",
        help="Output directory for processed artifacts (default: data/processed).",
    )
    parser.add_argument(
        "--min-interactions",
        type=int,
        default=3,
        help="Minimum interactions required per user (default: 3).",
    )
    args = parser.parse_args()

    stats = prepare_data(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        min_interactions=args.min_interactions,
    )
    print(
        f"Prepared data at {args.processed_dir}: "
        f"users={stats['num_users']}, items={stats['num_items']}, "
        f"train_interactions={stats['train_interactions_count']}, "
        f"val_cov={stats['val_coverage_pct']:.2f}%, test_cov={stats['test_coverage_pct']:.2f}%"
    )


if __name__ == "__main__":
    main()
