# Project: CineNext AI — Team 39
# File: tests/test_data_leakage_and_contract.py
# Responsible Student: Quách Tú Mỹ
# Purpose: Validate data contracts, zero leakage, and real MovieLens 1M SequenceDataset integration

from collections import Counter
import json
from pathlib import Path

import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from src.data.pad_sequence import pad_sequence
from src.data.sample_negatives import sample_negatives
from src.training.sequence_dataset import SequenceDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RAW_RATINGS_PATH = REPO_ROOT / "data" / "raw" / "ml-1m" / "ratings.dat"


def test_sequence_dataset_shapes_dtypes_and_padding_alignment() -> None:
    """Verify (B, L) shapes, torch.long dtype, shifted targets, and padding alignment."""
    train_sequences = {
        "1": [3, 7],
        "2": [3, 7, 11, 15],
        "3": [1, 2, 3, 4, 5, 6, 7],
        "4": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        "5": [10, 20, 30],
        "6": [11, 12, 13, 14, 15],
    }
    max_seq_len = 6
    dataset = SequenceDataset(
        train_sequences=train_sequences,
        num_items=50,
        max_seq_len=max_seq_len,
        pad_fn=pad_sequence,
        sample_neg_fn=sample_negatives,
        seed=42,
        pad_id=0,
    )

    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    batches = list(loader)
    assert len(batches) == 2
    assert batches[0]["input_ids"].shape == (4, max_seq_len)
    assert batches[1]["input_ids"].shape == (2, max_seq_len)

    for batch in batches:
        assert set(batch.keys()) == {"input_ids", "pos_ids", "neg_ids"}
        for key in ("input_ids", "pos_ids", "neg_ids"):
            assert batch[key].dtype == torch.long
        pad_in = batch["input_ids"] == 0
        pad_pos = batch["pos_ids"] == 0
        pad_neg = batch["neg_ids"] == 0
        assert torch.equal(pad_in, pad_pos)
        assert torch.equal(pad_pos, pad_neg)

    # User "2" (index 1): [3, 7, 11, 15] -> input [0, 0, 0, 3, 7, 11], pos [0, 0, 0, 7, 11, 15]
    assert batches[0]["input_ids"][1].tolist() == [0, 0, 0, 3, 7, 11]
    assert batches[0]["pos_ids"][1].tolist() == [0, 0, 0, 7, 11, 15]

    # User "4" (index 3): [1..12] -> left-truncated to last 6 shifted steps
    assert batches[0]["input_ids"][3].tolist() == [6, 7, 8, 9, 10, 11]
    assert batches[0]["pos_ids"][3].tolist() == [7, 8, 9, 10, 11, 12]


def test_sequence_dataset_filters_short_users_and_sorts_deterministically() -> None:
    """Verify users with len(train_seq) < 2 are skipped and user order is deterministic."""
    str_dataset = SequenceDataset(
        train_sequences={
            "10": [1, 2, 3],
            "1": [],
            "2": [4],
            "3": [5, 6],
            "20": [7, 8, 9, 10],
        },
        num_items=30,
        max_seq_len=5,
        pad_fn=pad_sequence,
        sample_neg_fn=sample_negatives,
    )
    assert str_dataset.skipped_short_users == 2
    assert str_dataset.user_ids == ["3", "10", "20"]
    assert len(str_dataset) == 3

    int_dataset = SequenceDataset(
        train_sequences={10: [1, 2], 2: [3, 4], 1: [9]},
        num_items=20,
        max_seq_len=5,
        pad_fn=pad_sequence,
        sample_neg_fn=sample_negatives,
    )
    assert int_dataset.skipped_short_users == 1
    assert int_dataset.user_ids == [2, 10]
    assert len(int_dataset) == 2


def test_sequence_dataset_set_epoch_reproducibility() -> None:
    """Verify set_epoch() gives deterministic negatives per epoch and refreshes across epochs."""
    train_sequences = {
        "1": [1, 2, 3, 4, 5],
        "2": [6, 7, 8, 9],
        "3": [10, 11, 12, 13, 14, 15],
    }
    ds_a = SequenceDataset(
        train_sequences=train_sequences,
        num_items=200,
        max_seq_len=8,
        pad_fn=pad_sequence,
        sample_neg_fn=sample_negatives,
        seed=42,
    )
    ds_b = SequenceDataset(
        train_sequences=train_sequences,
        num_items=200,
        max_seq_len=8,
        pad_fn=pad_sequence,
        sample_neg_fn=sample_negatives,
        seed=42,
    )

    epoch0_a = [ds_a[i] for i in range(len(ds_a))]
    epoch0_b = [ds_b[i] for i in range(len(ds_b))]
    for item_a, item_b in zip(epoch0_a, epoch0_b):
        assert torch.equal(item_a["input_ids"], item_b["input_ids"])
        assert torch.equal(item_a["pos_ids"], item_b["pos_ids"])
        assert torch.equal(item_a["neg_ids"], item_b["neg_ids"])

    ds_a.set_epoch(1)
    epoch1_a = [ds_a[i] for i in range(len(ds_a))]
    any_diff = False
    for item_0, item_1 in zip(epoch0_a, epoch1_a):
        assert torch.equal(item_0["input_ids"], item_1["input_ids"])
        assert torch.equal(item_0["pos_ids"], item_1["pos_ids"])
        if not torch.equal(item_0["neg_ids"], item_1["neg_ids"]):
            any_diff = True
    assert any_diff

    ds_a.set_epoch(0)
    epoch0_reset = [ds_a[i] for i in range(len(ds_a))]
    for item_0, item_reset in zip(epoch0_a, epoch0_reset):
        assert torch.equal(item_0["neg_ids"], item_reset["neg_ids"])


def test_sequence_dataset_negatives_exclude_padding_and_train_history() -> None:
    """Verify neg_ids are 0 at padded positions and never 0 or in user's train history."""
    num_items = 25
    train_sequences = {
        "1": [1, 2, 3, 4],
        "2": [5, 10, 15, 20, 25],
        "3": [2, 4, 6, 8, 10, 12],
    }
    dataset = SequenceDataset(
        train_sequences=train_sequences,
        num_items=num_items,
        max_seq_len=6,
        pad_fn=pad_sequence,
        sample_neg_fn=sample_negatives,
        seed=42,
    )

    for epoch in range(3):
        dataset.set_epoch(epoch)
        for idx in range(len(dataset)):
            sample = dataset[idx]
            history = set(dataset.train_seqs[idx])
            pos_list = sample["pos_ids"].tolist()
            neg_list = sample["neg_ids"].tolist()
            for pos_id, neg_id in zip(pos_list, neg_list):
                if pos_id == 0:
                    assert neg_id == 0
                else:
                    assert 1 <= neg_id <= num_items
                    assert neg_id not in history


def test_sequence_dataset_does_not_leak_held_out_targets() -> None:
    """Verify held-out val/test targets are NOT excluded from training negative sampling."""
    # Item 3 is held out as val/test; train only observes {1, 2}.
    tight_dataset = SequenceDataset(
        train_sequences={"1": [1, 2]},
        num_items=3,
        max_seq_len=4,
        pad_fn=pad_sequence,
        sample_neg_fn=sample_negatives,
        seed=42,
    )
    assert tight_dataset.forbidden_sets == [frozenset({1, 2})]
    sample = tight_dataset[0]
    assert sample["pos_ids"].tolist() == [0, 0, 0, 2]
    # Because held-out item 3 is NOT masked out, it is the only eligible negative.
    assert sample["neg_ids"].tolist() == [0, 0, 0, 3]

    # With catalog {1..5}, train {1, 2, 3}, and held-out val=4, test=5, both 4 and 5 are sampleable.
    multi_dataset = SequenceDataset(
        train_sequences={"1": [1, 2, 3]},
        num_items=5,
        max_seq_len=4,
        pad_fn=pad_sequence,
        sample_neg_fn=sample_negatives,
        seed=42,
    )
    assert multi_dataset.forbidden_sets == [frozenset({1, 2, 3})]
    sampled_negs: set[int] = set()
    for epoch in range(20):
        multi_dataset.set_epoch(epoch)
        negs = multi_dataset[0]["neg_ids"].tolist()
        sampled_negs.update(item_id for item_id in negs if item_id != 0)
    assert sampled_negs == {4, 5}


@pytest.fixture(scope="module")
def processed_artifacts() -> dict:
    """Load real processed MovieLens 1M artifacts; skip only if splits.json does not exist."""
    splits_path = PROCESSED_DIR / "splits.json"
    if not splits_path.is_file():
        pytest.skip("data/processed/splits.json does not exist; run scripts/prepare_data.py")

    with splits_path.open("r", encoding="utf-8") as f:
        splits = json.load(f)
    with (PROCESSED_DIR / "item_mapping.json").open("r", encoding="utf-8") as f:
        item_mapping = json.load(f)
    with (PROCESSED_DIR / "user_mapping.json").open("r", encoding="utf-8") as f:
        user_mapping = json.load(f)
    with (PROCESSED_DIR / "dataset_stats.json").open("r", encoding="utf-8") as f:
        dataset_stats = json.load(f)
    movies_df = pd.read_csv(PROCESSED_DIR / "movies.csv")

    return {
        "splits": splits,
        "item_mapping": item_mapping,
        "user_mapping": user_mapping,
        "dataset_stats": dataset_stats,
        "movies_df": movies_df,
    }


def test_ml1m_mappings_and_zero_pad_invariants(processed_artifacts: dict) -> None:
    """Verify PAD_ID=0 exclusion and contiguous 1..N bijections in real ML-1M artifacts."""
    splits = processed_artifacts["splits"]
    item_mapping = processed_artifacts["item_mapping"]
    user_mapping = processed_artifacts["user_mapping"]
    movies_df = processed_artifacts["movies_df"]

    num_items = item_mapping["num_items"]
    num_users = user_mapping["num_users"]

    assert item_mapping["pad_id"] == 0
    assert num_items > 0
    assert num_users == len(splits)

    raw_to_item = item_mapping["raw_to_id"]
    item_to_raw = item_mapping["id_to_raw"]
    assert 0 not in raw_to_item.values()
    assert "0" not in item_to_raw
    assert set(raw_to_item.values()) == set(range(1, num_items + 1))
    assert {int(k) for k in item_to_raw.keys()} == set(range(1, num_items + 1))

    prev_raw_movie = 0
    for item_id in range(1, num_items + 1):
        raw_movie_id = int(item_to_raw[str(item_id)])
        assert raw_to_item[str(raw_movie_id)] == item_id
        assert raw_movie_id > prev_raw_movie
        prev_raw_movie = raw_movie_id

    raw_to_user = user_mapping["raw_to_id"]
    user_to_raw = user_mapping["id_to_raw"]
    assert 0 not in raw_to_user.values()
    assert "0" not in user_to_raw
    assert set(raw_to_user.values()) == set(range(1, num_users + 1))
    assert {int(k) for k in user_to_raw.keys()} == set(range(1, num_users + 1))
    assert set(splits.keys()) == {str(uid) for uid in range(1, num_users + 1)}

    for user_id in range(1, num_users + 1):
        raw_user_id = int(user_to_raw[str(user_id)])
        assert raw_to_user[str(raw_user_id)] == user_id

    assert 0 not in set(movies_df["item_id"].tolist())
    assert 0 not in set(movies_df["raw_movie_id"].tolist())


def test_ml1m_train_vocabulary_coverage_and_no_val_test_leakage(
    processed_artifacts: dict,
) -> None:
    """Verify full 1..num_items train vocab coverage and strict train/val/test disjointness."""
    splits = processed_artifacts["splits"]
    num_items = processed_artifacts["item_mapping"]["num_items"]

    seen_in_train: set[int] = set()
    for uid, entry in splits.items():
        train_seq = entry["train"]
        val_item = entry["val"]
        test_item = entry["test"]

        assert len(train_seq) >= 1, f"User {uid} has empty train sequence"
        assert 0 not in train_seq, f"PAD_ID=0 found in train for user {uid}"
        assert val_item != 0, f"PAD_ID=0 found in val for user {uid}"
        assert test_item != 0, f"PAD_ID=0 found in test for user {uid}"

        train_set = set(train_seq)
        assert len(train_set) == len(train_seq), f"Duplicate items in train for user {uid}"
        assert all(1 <= item_id <= num_items for item_id in train_seq)
        seen_in_train.update(train_set)

        if val_item is not None:
            assert 1 <= val_item <= num_items
            assert val_item not in train_set, f"val leaked into train for user {uid}"
        if test_item is not None:
            assert 1 <= test_item <= num_items
            assert test_item not in train_set, f"test leaked into train for user {uid}"
        if val_item is not None and test_item is not None:
            assert val_item != test_item, f"val == test for user {uid}"

    # Every mapped item must appear at least once in training (zero val/test-only items).
    assert seen_in_train == set(range(1, num_items + 1))


def test_ml1m_chronological_order_against_raw_ratings(processed_artifacts: dict) -> None:
    """Verify max(train_ts) <= val_ts <= test_ts on 50 deterministic users against ratings.dat."""
    assert RAW_RATINGS_PATH.is_file(), f"Missing raw ratings file: {RAW_RATINGS_PATH}"

    splits = processed_artifacts["splits"]
    item_mapping = processed_artifacts["item_mapping"]
    user_mapping = processed_artifacts["user_mapping"]
    num_users = user_mapping["num_users"]

    step = max(1, num_users // 50)
    sampled_mapped_uids = list(range(1, num_users + 1, step))[:49]
    if num_users not in sampled_mapped_uids:
        sampled_mapped_uids.append(num_users)

    raw_to_mapped_uid = {
        int(user_mapping["id_to_raw"][str(uid)]): uid for uid in sampled_mapped_uids
    }
    raw_events_by_uid: dict[int, list[tuple[int, int]]] = {
        raw_uid: [] for raw_uid in raw_to_mapped_uid
    }

    with RAW_RATINGS_PATH.open("r", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("::")
            raw_uid = int(parts[0])
            if raw_uid in raw_events_by_uid:
                raw_movie_id = int(parts[1])
                timestamp = int(parts[3])
                raw_events_by_uid[raw_uid].append((raw_movie_id, timestamp))

    raw_to_item = item_mapping["raw_to_id"]
    for raw_uid, mapped_uid in raw_to_mapped_uid.items():
        # Match deduplication contract: keep earliest (timestamp, movie_id) per movie_id.
        earliest_by_movie: dict[int, int] = {}
        for raw_movie_id, ts in raw_events_by_uid[raw_uid]:
            if raw_movie_id not in earliest_by_movie or ts < earliest_by_movie[raw_movie_id]:
                earliest_by_movie[raw_movie_id] = ts

        ordered_events = sorted(
            earliest_by_movie.items(),
            key=lambda pair: (pair[1], pair[0]),
        )
        assert len(ordered_events) >= 3

        train_events = ordered_events[:-2]
        val_movie, val_ts = ordered_events[-2]
        test_movie, test_ts = ordered_events[-1]

        train_timestamps = [ts for _, ts in train_events]
        assert train_timestamps == sorted(train_timestamps)
        assert max(train_timestamps) <= val_ts <= test_ts

        expected_train = [raw_to_item[str(m)] for m, _ in train_events]
        expected_val = raw_to_item.get(str(val_movie))
        expected_test = raw_to_item.get(str(test_movie))

        actual = splits[str(mapped_uid)]
        assert actual["train"] == expected_train
        assert actual["val"] == expected_val
        assert actual["test"] == expected_test


def test_ml1m_dataset_stats_and_movies_csv_contract(processed_artifacts: dict) -> None:
    """Verify dataset_stats.json coverage counts and movies.csv match splits.json exactly."""
    splits = processed_artifacts["splits"]
    item_mapping = processed_artifacts["item_mapping"]
    stats = processed_artifacts["dataset_stats"]
    movies_df = processed_artifacts["movies_df"]

    num_users = len(splits)
    num_items = item_mapping["num_items"]

    assert list(movies_df.columns) == ["item_id", "raw_movie_id", "title", "genres"]
    assert len(movies_df) == num_items
    assert movies_df["item_id"].tolist() == list(range(1, num_items + 1))
    assert movies_df["raw_movie_id"].tolist() == [
        int(item_mapping["id_to_raw"][str(i)]) for i in range(1, num_items + 1)
    ]
    assert not movies_df["title"].isna().any()
    assert not movies_df["genres"].isna().any()

    expected_train_count = sum(len(entry["train"]) for entry in splits.values())
    expected_eligible_val = sum(1 for entry in splits.values() if entry["val"] is not None)
    expected_excluded_val = num_users - expected_eligible_val
    expected_eligible_test = sum(1 for entry in splits.values() if entry["test"] is not None)
    expected_excluded_test = num_users - expected_eligible_test

    assert stats["pad_id"] == 0
    assert stats["num_users"] == num_users
    assert stats["num_items"] == num_items
    assert stats["train_interactions_count"] == expected_train_count
    assert stats["eligible_val_users"] == expected_eligible_val
    assert stats["excluded_val_unseen"] == expected_excluded_val
    assert stats["val_coverage_pct"] == pytest.approx(100.0 * expected_eligible_val / num_users)
    assert stats["eligible_test_users"] == expected_eligible_test
    assert stats["excluded_test_unseen"] == expected_excluded_test
    assert stats["test_coverage_pct"] == pytest.approx(100.0 * expected_eligible_test / num_users)

    # Verify top_10_train_movies reflects strictly train interactions.
    train_counts = Counter(
        item_id for entry in splits.values() for item_id in entry["train"]
    )
    top_10 = stats["top_10_train_movies"]
    assert len(top_10) == 10
    expected_top_10 = sorted(train_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    assert [int(entry["item_id"]) for entry in top_10] == [item_id for item_id, _ in expected_top_10]
    assert [int(entry["train_count"]) for entry in top_10] == [count for _, count in expected_top_10]


def test_ml1m_sequence_dataset_dataloader_one_batch(processed_artifacts: dict) -> None:
    """Run real 1-batch DataLoader(batch_size=128) on full ML-1M train sequences."""
    splits = processed_artifacts["splits"]
    num_items = processed_artifacts["item_mapping"]["num_items"]

    train_sequences = {uid: entry["train"] for uid, entry in splits.items()}
    dataset = SequenceDataset(
        train_sequences=train_sequences,
        num_items=num_items,
        max_seq_len=100,
        pad_fn=pad_sequence,
        sample_neg_fn=sample_negatives,
        seed=42,
        pad_id=0,
    )
    assert dataset.skipped_short_users == 0
    assert len(dataset) == len(splits)

    shuffled_loader = DataLoader(
        dataset,
        batch_size=128,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
    )
    batch = next(iter(shuffled_loader))
    assert set(batch.keys()) == {"input_ids", "pos_ids", "neg_ids"}
    for key in ("input_ids", "pos_ids", "neg_ids"):
        tensor = batch[key]
        assert tensor.shape == (128, 100)
        assert tensor.dtype == torch.long
        assert torch.isfinite(tensor.float()).all()
        assert int(tensor.min().item()) >= 0
        assert int(tensor.max().item()) <= num_items

    pad_in = batch["input_ids"] == 0
    pad_pos = batch["pos_ids"] == 0
    pad_neg = batch["neg_ids"] == 0
    assert torch.equal(pad_in, pad_pos)
    assert torch.equal(pad_pos, pad_neg)

    # Also verify exact non-overlap between sampled negatives and user train history.
    ordered_loader = DataLoader(dataset, batch_size=128, shuffle=False)
    ordered_batch = next(iter(ordered_loader))
    for row_idx in range(128):
        history = dataset.forbidden_sets[row_idx]
        pos_row = ordered_batch["pos_ids"][row_idx].tolist()
        neg_row = ordered_batch["neg_ids"][row_idx].tolist()
        for pos_id, neg_id in zip(pos_row, neg_row):
            if pos_id == 0:
                assert neg_id == 0
            else:
                assert 1 <= neg_id <= num_items
                assert neg_id not in history
