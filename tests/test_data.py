# Project: CineNext AI — Team 39
# File: tests/test_data.py
# Responsible Student: Quách Tú Mỹ
# Purpose: Unit tests for all src/data modules and preprocessing edge cases

import json
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.build_sequences import build_sequences
from src.data.compute_dataset_stats import compute_dataset_stats
from src.data.load_movielens import load_movielens
from src.data.pad_sequence import pad_sequence
from src.data.sample_negatives import sample_negatives
from src.data.split_leave_one_out import split_leave_one_out

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def temp_dir() -> Iterator[Path]:
    """Create and clean up a temporary directory without shared basetemp permissions."""
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


def _write_raw_movielens(
    raw_dir: Path,
    ratings_lines: list[str],
    movies_lines: list[str],
) -> None:
    """Write synthetic ratings.dat and movies.dat files into raw_dir."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "ratings.dat").write_text("\n".join(ratings_lines) + "\n", encoding="latin-1")
    (raw_dir / "movies.dat").write_text("\n".join(movies_lines) + "\n", encoding="latin-1")


def test_load_movielens_dedup_tiebreak_and_encoding(temp_dir: Path) -> None:
    """Verify earliest-timestamp deduplication, deterministic tie-break, and latin-1 loading."""
    ratings_lines = [
        "2::30::4::200",
        "1::20::5::100",
        "1::15::4::100",  # Same timestamp as movie 10; movie 10 must sort first
        "1::10::3::100",
        "1::20::1::300",  # Duplicate (user 1, movie 20) at later timestamp -> dropped
        "1::20::2::50",   # Earlier duplicate (user 1, movie 20) -> kept
    ]
    movies_lines = [
        "10::Café Movie (1995)::Drama",
        "15::Adventure (1995)::Adventure",
        "20::Action Film (1996)::Action|Sci-Fi",
        "30::Comedy (1997)::Comedy",
    ]
    _write_raw_movielens(temp_dir, ratings_lines, movies_lines)

    ratings_df, movies_df, raw_count = load_movielens(temp_dir)

    assert raw_count == 6
    assert list(ratings_df.columns) == ["user_id", "movie_id", "rating", "timestamp"]
    for col in ratings_df.columns:
        assert ratings_df[col].dtype == np.int64

    # Expect 4 deduplicated rows sorted by (user_id, timestamp, movie_id)
    assert len(ratings_df) == 4
    expected_pairs = [(1, 20), (1, 10), (1, 15), (2, 30)]
    actual_pairs = list(zip(ratings_df["user_id"].tolist(), ratings_df["movie_id"].tolist()))
    assert actual_pairs == expected_pairs
    # Kept earliest rating (2 at ts=50) for (user 1, movie 20)
    assert int(ratings_df.loc[0, "rating"]) == 2
    assert int(ratings_df.loc[0, "timestamp"]) == 50

    assert list(movies_df.columns) == ["movie_id", "title", "genres"]
    assert "Café Movie (1995)" in movies_df["title"].tolist()


@pytest.mark.parametrize(
    ("bad_rating_line", "error_match"),
    [
        ("0::10::4::100", "user_id"),
        ("1::0::4::100", "movie_id"),
        ("1::10::0::100", "rating"),
        ("1::10::6::100", "rating"),
        ("1::10::abc::100", "integer"),
        ("1::10::4::", "null"),
    ],
)
def test_load_movielens_validation_errors(
    temp_dir: Path,
    bad_rating_line: str,
    error_match: str,
) -> None:
    """Verify load_movielens rejects invalid IDs, out-of-range ratings, and non-integers."""
    _write_raw_movielens(
        temp_dir,
        [bad_rating_line],
        ["10::Movie (1995)::Drama"],
    )
    with pytest.raises(ValueError, match=error_match):
        load_movielens(temp_dir)


def test_load_movielens_missing_files(temp_dir: Path) -> None:
    """Verify FileNotFoundError when ratings.dat or movies.dat is missing."""
    with pytest.raises(FileNotFoundError):
        load_movielens(temp_dir)


def test_build_sequences_sorting_and_min_interactions() -> None:
    """Verify k < 3 filtering, user ordering, and deterministic (timestamp, movie_id) sort."""
    df = pd.DataFrame(
        [
            {"user_id": 20, "movie_id": 5, "timestamp": 10},
            {"user_id": 20, "movie_id": 2, "timestamp": 10},  # tie-break -> 2 before 5
            {"user_id": 20, "movie_id": 9, "timestamp": 20},
            {"user_id": 5, "movie_id": 100, "timestamp": 30},
            {"user_id": 5, "movie_id": 50, "timestamp": 10},
            {"user_id": 5, "movie_id": 75, "timestamp": 20},
            {"user_id": 10, "movie_id": 1, "timestamp": 10},  # k=2 user -> filtered out
            {"user_id": 10, "movie_id": 2, "timestamp": 20},
        ]
    )

    sequences = build_sequences(df, min_interactions=3)

    assert list(sequences.keys()) == [5, 20]
    assert sequences[5] == [50, 75, 100]
    assert sequences[20] == [2, 5, 9]


def test_build_sequences_invalid_args() -> None:
    """Verify build_sequences validates min_interactions and required columns."""
    with pytest.raises(ValueError):
        build_sequences(pd.DataFrame(), min_interactions=0)
    with pytest.raises(ValueError):
        build_sequences(pd.DataFrame({"user_id": [1]}), min_interactions=3)


def test_split_leave_one_out_zero_leakage_and_mappings() -> None:
    """Verify LOO split, contiguous 1-based mappings, and unseen val/test mapped to None."""
    raw_sequences = {
        20: [100, 200, 300, 999],  # train=[100, 200], val=300 (in u10 train), test=999 (unseen)
        10: [300, 100, 888, 200],  # train=[300, 100], val=888 (unseen), test=200 (in u20 train)
    }

    splits, item_mapping, user_mapping = split_leave_one_out(raw_sequences)

    # User mapping sorted by raw user_id ascending: 10 -> 1, 20 -> 2
    assert user_mapping == {
        "num_users": 2,
        "raw_to_id": {"10": 1, "20": 2},
        "id_to_raw": {"1": 10, "2": 20},
    }

    # Item mapping includes ONLY train items {100, 200, 300}; unseen 888 and 999 are excluded!
    assert item_mapping["pad_id"] == 0
    assert item_mapping["num_items"] == 3
    assert item_mapping["raw_to_id"] == {"100": 1, "200": 2, "300": 3}
    assert item_mapping["id_to_raw"] == {"1": 100, "2": 200, "3": 300}
    assert "888" not in item_mapping["raw_to_id"]
    assert "999" not in item_mapping["raw_to_id"]

    # User 1 (raw 10): train=[300->3, 100->1], val=888->None, test=200->2
    assert splits["1"] == {"train": [3, 1], "val": None, "test": 2}
    # User 2 (raw 20): train=[100->1, 200->2], val=300->3, test=999->None
    assert splits["2"] == {"train": [1, 2], "val": 3, "test": None}


def test_split_leave_one_out_rejects_short_sequence() -> None:
    """Verify split_leave_one_out raises ValueError for sequences with < 3 items."""
    with pytest.raises(ValueError):
        split_leave_one_out({1: [10, 20]})


def test_pad_sequence_left_pad_and_left_truncate() -> None:
    """Verify left-padding, left-truncation, exact length, and input immutability."""
    original = [12, 45, 7]
    assert pad_sequence(original, max_seq_len=5) == [0, 0, 12, 45, 7]
    assert original == [12, 45, 7]
    assert pad_sequence([], max_seq_len=3, pad_id=0) == [0, 0, 0]
    assert pad_sequence([1, 2, 3, 4, 5], max_seq_len=3) == [3, 4, 5]
    assert pad_sequence([1, 2, 3], max_seq_len=3) == [1, 2, 3]
    assert pad_sequence([9], max_seq_len=3, pad_id=7) == [7, 7, 9]

    with pytest.raises(ValueError):
        pad_sequence([1, 2], max_seq_len=0)


def test_sample_negatives_boundaries_and_reproducibility() -> None:
    """Verify negative sampling excludes 0 and forbidden items across both sampling regimes."""
    rng_a = np.random.default_rng(123)
    rng_b = np.random.default_rng(123)

    forbidden = {0, 1, 2, 4, 99}  # includes 0 and out-of-range 99 safely
    samples_a = sample_negatives(num_items=10, forbidden_items=forbidden, count=50, rng=rng_a)
    samples_b = sample_negatives(num_items=10, forbidden_items=forbidden, count=50, rng=rng_b)

    assert samples_a == samples_b
    assert len(samples_a) == 50
    assert all(1 <= item <= 10 and item not in {1, 2, 4} for item in samples_a)

    # Low-acceptance regime (19/20 forbidden -> only item 17 eligible)
    only_17 = sample_negatives(
        num_items=20,
        forbidden_items=set(range(1, 21)) - {17},
        count=15,
        rng=np.random.default_rng(7),
    )
    assert only_17 == [17] * 15

    # count == 0 returns [] even when all items are forbidden
    assert sample_negatives(num_items=5, forbidden_items={1, 2, 3, 4, 5}, count=0) == []


def test_sample_negatives_validation_errors() -> None:
    """Verify sample_negatives rejects invalid counts, num_items, and empty eligible pool."""
    with pytest.raises(ValueError):
        sample_negatives(num_items=0, forbidden_items=set(), count=1)
    with pytest.raises(ValueError):
        sample_negatives(num_items=5, forbidden_items=set(), count=-1)
    with pytest.raises(ValueError):
        sample_negatives(num_items=3, forbidden_items={1, 2, 3}, count=1)


def test_compute_dataset_stats_exact_metrics_and_train_only_top10() -> None:
    """Verify stats computation, coverage metrics, sparsity, and strictly train-only top movies."""
    splits = {
        "1": {"train": [1, 2], "val": 3, "test": None},
        "2": {"train": [2, 3, 1], "val": None, "test": 3},
        "3": {"train": [2], "val": 3, "test": 3},
    }
    item_mapping = {
        "pad_id": 0,
        "num_items": 3,
        "raw_to_id": {"10": 1, "20": 2, "30": 3},
        "id_to_raw": {"1": 10, "2": 20, "3": 30},
    }
    movies_df = pd.DataFrame(
        [
            {"movie_id": 10, "title": "Movie Ten", "genres": "Drama"},
            {"movie_id": 20, "title": "Movie Twenty", "genres": "Action"},
            {"movie_id": 30, "title": "Movie Thirty", "genres": "Comedy"},
        ]
    )

    stats = compute_dataset_stats(
        raw_ratings_count=15,
        clean_ratings_count=12,
        splits=splits,
        item_mapping=item_mapping,
        movies_df=movies_df,
    )

    # Confirm JSON serializable
    json.dumps(stats)

    assert stats["raw_ratings_count"] == 15
    assert stats["clean_interactions_count"] == 12
    assert stats["duplicates_removed"] == 3
    assert stats["num_users"] == 3
    assert stats["num_items"] == 3
    assert stats["pad_id"] == 0
    assert stats["train_interactions_count"] == 6
    assert stats["density"] == pytest.approx(6 / 9)
    assert stats["sparsity"] == pytest.approx(1.0 - 6 / 9)

    assert stats["train_seq_len_stats"] == {
        "min": 1,
        "median": 2.0,
        "mean": 2.0,
        "p90": pytest.approx(2.8),
        "max": 3,
    }
    assert stats["total_seq_len_stats"] == {
        "min": 3,
        "median": 4.0,
        "mean": 4.0,
        "p90": pytest.approx(4.8),
        "max": 5,
    }

    assert stats["eligible_val_users"] == 2
    assert stats["excluded_val_unseen"] == 1
    assert stats["val_coverage_pct"] == pytest.approx(200.0 / 3.0)
    assert stats["eligible_test_users"] == 2
    assert stats["excluded_test_unseen"] == 1
    assert stats["test_coverage_pct"] == pytest.approx(200.0 / 3.0)

    # Item 3 appears 4 times in val/test, ONLY 1 time in train -> must rank 3rd behind item 2 (3) and item 1 (2).
    top_movies = stats["top_10_train_movies"]
    assert [(m["item_id"], m["train_count"]) for m in top_movies] == [
        (2, 3),
        (1, 2),
        (3, 1),
    ]
    assert top_movies[0]["title"] == "Movie Twenty"


def test_compute_dataset_stats_empty_splits() -> None:
    """Verify compute_dataset_stats handles empty splits without division by zero."""
    stats = compute_dataset_stats(
        raw_ratings_count=0,
        clean_ratings_count=0,
        splits={},
        item_mapping={"pad_id": 0, "num_items": 0, "raw_to_id": {}, "id_to_raw": {}},
        movies_df=pd.DataFrame(columns=["movie_id", "title", "genres"]),
    )
    assert stats["num_users"] == 0
    assert stats["density"] == 0.0
    assert stats["val_coverage_pct"] == 0.0
    assert stats["top_10_train_movies"] == []


def test_prepare_data_end_to_end_synthetic(temp_dir: Path) -> None:
    """Verify scripts/prepare_data.py CLI writes all 5 processed artifacts cleanly."""
    raw_dir = temp_dir / "raw" / "ml-1m"
    processed_dir = temp_dir / "processed"
    ratings_lines = [
        "1::10::5::100",
        "1::20::4::200",
        "1::30::3::300",
        "2::20::5::100",
        "2::10::4::200",
        "2::40::3::300",  # item 40 unseen in train
        "3::10::5::100",
        "3::20::4::200",  # user 3 has k=2 -> filtered out
    ]
    movies_lines = [
        "10::Alpha::Drama",
        "20::Beta::Action",
        "30::Gamma::Comedy",
        "40::Delta::Horror",
    ]
    _write_raw_movielens(raw_dir, ratings_lines, movies_lines)

    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "prepare_data.py"),
            "--raw-dir",
            str(raw_dir),
            "--processed-dir",
            str(processed_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "users=2" in result.stdout

    stats = json.loads((processed_dir / "dataset_stats.json").read_text(encoding="utf-8"))
    assert stats["num_users"] == 2
    assert stats["num_items"] == 2  # only 10 and 20 appear in train!
    for fname in (
        "splits.json",
        "item_mapping.json",
        "user_mapping.json",
        "movies.csv",
        "dataset_stats.json",
    ):
        assert (processed_dir / fname).is_file()

    movies_out = pd.read_csv(processed_dir / "movies.csv")
    assert list(movies_out.columns) == ["item_id", "raw_movie_id", "title", "genres"]
    assert movies_out["item_id"].tolist() == [1, 2]
    assert movies_out["raw_movie_id"].tolist() == [10, 20]
