# Project: CineNext AI — Team 39
# File: tests/test_baselines.py
# Responsible Student: Quách Tú Mỹ
# Purpose: Unit tests for PopularityRecommender, GRU4Rec, padding/causal invariance, and gru4rec.yaml

import json
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src.models.gru4rec import GRU4Rec
from src.models.popularity import PopularityRecommender

REPO_ROOT = Path(__file__).resolve().parent.parent
GRU4REC_CONFIG_PATH = REPO_ROOT / "configs" / "gru4rec.yaml"


@pytest.fixture
def temp_dir() -> Iterator[Path]:
    """Create and clean up a temporary directory without shared basetemp permissions."""
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


def test_popularity_train_only_counting_pad_exclusion_and_fresh_copy() -> None:
    """Verify Popularity counts strictly on train sequences and excludes PAD_ID=0."""
    train_sequences = {
        "1": [0, 2, 3, 2],
        "2": [3, 4, 0],
        "3": [2],
    }
    model = PopularityRecommender().fit(train_sequences=train_sequences, num_items=5, pad_id=0)

    assert model.num_items == 5
    assert model.pad_id == 0
    assert model.item_counts is not None
    assert model.item_counts.shape == (6,)
    assert model.item_counts.dtype == np.float32
    assert np.isneginf(model.item_counts[0])

    scores = model.predict_scores()
    assert scores.shape == (6,)
    assert scores.dtype == np.float32
    assert np.isneginf(scores[0])
    # Item counts: item 1->0, item 2->3, item 3->2, item 4->1, item 5->0
    assert scores[1:].tolist() == [0.0, 3.0, 2.0, 1.0, 0.0]

    # Mutating returned copy must not alter internal model counts.
    scores[2] = -999.0
    assert model.predict_scores()[2] == 3.0


def test_popularity_history_exclusion_and_deterministic_tie_breaking() -> None:
    """Verify history masking and ascending item_id tie-breaking in recommend()."""
    train_sequences = {
        1: [4, 2, 5, 1],
        2: [4, 2],
    }
    # Counts: 1->1, 2->2, 3->0, 4->2, 5->1, 6->0
    model = PopularityRecommender().fit(train_sequences=train_sequences, num_items=6)

    # Without exclusion: ties (2,4)=2.0 -> 2 before 4; (1,5)=1.0 -> 1 before 5; (3,6)=0.0 -> 3 before 6.
    all_recs = model.recommend(history=[2, 1], top_k=6, exclude_seen=False)
    assert all_recs == [
        (2, 2.0),
        (4, 2.0),
        (1, 1.0),
        (5, 1.0),
        (3, 0.0),
        (6, 0.0),
    ]

    # With exclusion: items 2, 1, plus pad 0 and invalid ID 99 are ignored/masked cleanly.
    filtered_recs = model.recommend(history=[0, 2, 1, 99], top_k=10, exclude_seen=True)
    assert filtered_recs == [
        (4, 2.0),
        (5, 1.0),
        (3, 0.0),
        (6, 0.0),
    ]
    assert all(item_id != 0 for item_id, _ in filtered_recs)

    # All items seen -> empty recommendation list.
    assert model.recommend(history=[1, 2, 3, 4, 5, 6], top_k=5, exclude_seen=True) == []


def test_popularity_validation_and_json_roundtrip(temp_dir: Path) -> None:
    """Verify input validation and exact JSON schema save/load round-trip."""
    with pytest.raises(ValueError):
        PopularityRecommender().fit({"1": [1]}, num_items=0)
    with pytest.raises(ValueError):
        PopularityRecommender().fit({"1": [1]}, num_items=5, pad_id=1)
    with pytest.raises(ValueError):
        PopularityRecommender().fit({"1": [6]}, num_items=5)

    unfitted = PopularityRecommender()
    with pytest.raises(RuntimeError):
        unfitted.predict_scores()

    model = PopularityRecommender().fit({"1": [3, 1, 3], "2": [2]}, num_items=4)
    ckpt_path = temp_dir / "checkpoints" / "popularity.json"
    saved_path = model.save(ckpt_path)
    assert saved_path == ckpt_path
    assert ckpt_path.is_file()

    with ckpt_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    assert payload == {
        "model_name": "popularity",
        "num_items": 4,
        "pad_id": 0,
        "item_counts": {"1": 1, "2": 1, "3": 2, "4": 0},
    }

    loaded = PopularityRecommender.load(ckpt_path)
    np.testing.assert_array_equal(loaded.predict_scores(), model.predict_scores())
    assert loaded.recommend([3], top_k=4) == model.recommend([3], top_k=4)


def test_gru4rec_shapes_padding_zero_and_predict_all_masking() -> None:
    """Verify GRU4Rec tensor shapes, pad embedding zeroing, and column 0 == -inf."""
    torch.manual_seed(42)
    model = GRU4Rec(
        num_items=20,
        max_seq_len=8,
        embedding_dim=16,
        hidden_dim=16,
        num_layers=1,
        dropout=0.2,
        pad_id=0,
    )
    assert torch.equal(model.item_emb.weight[0], torch.zeros(16))

    model.eval()
    input_ids = torch.tensor([[0, 0, 3, 7, 12], [1, 2, 4, 8, 16]], dtype=torch.long)
    seq_repr = model(input_ids)
    assert seq_repr.shape == (2, 5, 16)
    assert torch.isfinite(seq_repr).all()

    pos_ids = torch.tensor([[0, 0, 7, 12, 15], [2, 4, 8, 16, 19]], dtype=torch.long)
    seq_scores = model.score_items(seq_repr, pos_ids)
    assert seq_scores.shape == (2, 5)
    assert torch.isfinite(seq_scores).all()

    cand_ids = torch.tensor([[5, 6, 7], [10, 11, 12]], dtype=torch.long)
    cand_scores = model.score_items(seq_repr[:, -1, :], cand_ids)
    assert cand_scores.shape == (2, 3)
    assert torch.isfinite(cand_scores).all()

    all_logits = model.predict_all(input_ids)
    assert all_logits.shape == (2, 21)
    assert torch.isneginf(all_logits[:, 0]).all()
    assert torch.isfinite(all_logits[:, 1:]).all()


def test_gru4rec_strict_left_padding_and_causal_invariance() -> None:
    """Verify left-padding never drifts hidden states and future tokens never affect past."""
    torch.manual_seed(7)
    model = GRU4Rec(
        num_items=30,
        max_seq_len=10,
        embedding_dim=16,
        hidden_dim=24,
        num_layers=2,
        dropout=0.25,
        pad_id=0,
    )
    model.eval()

    # Left-padding invariance: [0, 0, 5, 8] vs [0, 0, 0, 0, 5, 8]
    short_pad = torch.tensor([[0, 0, 5, 8]], dtype=torch.long)
    long_pad = torch.tensor([[0, 0, 0, 0, 5, 8]], dtype=torch.long)

    with torch.no_grad():
        out_short = model(short_pad)
        out_long = model(long_pad)

    assert torch.equal(out_short[:, :2, :], torch.zeros_like(out_short[:, :2, :]))
    assert torch.equal(out_long[:, :4, :], torch.zeros_like(out_long[:, :4, :]))
    torch.testing.assert_close(out_short[:, -2:, :], out_long[:, -2:, :], atol=1e-6, rtol=0.0)

    # Causal invariance: changing future token at index 3 must not alter indices 0..2.
    seq_a = torch.tensor([[0, 5, 8, 12]], dtype=torch.long)
    seq_b = torch.tensor([[0, 5, 8, 25]], dtype=torch.long)
    with torch.no_grad():
        rep_a = model(seq_a)
        rep_b = model(seq_b)

    torch.testing.assert_close(rep_a[:, :3, :], rep_b[:, :3, :], atol=1e-6, rtol=0.0)
    assert not torch.allclose(rep_a[:, 3, :], rep_b[:, 3, :])


def test_gru4rec_all_padding_rows_and_hidden_dim_projection() -> None:
    """Verify all-pad batches/rows and hidden_dim != embedding_dim produce finite results."""
    torch.manual_seed(11)
    model = GRU4Rec(
        num_items=15,
        max_seq_len=6,
        embedding_dim=12,
        hidden_dim=20,
        num_layers=1,
        dropout=0.2,
        pad_id=0,
    )
    assert isinstance(model.out_proj, torch.nn.Linear)

    # Pure all-padding batch must yield exact finite zeros and safe backward.
    all_pad = torch.zeros((2, 3), dtype=torch.long)
    out_all_pad = model(all_pad)
    assert out_all_pad.shape == (2, 3, 12)
    assert torch.isfinite(out_all_pad).all()
    assert torch.equal(out_all_pad, torch.zeros_like(out_all_pad))

    logits_all_pad = model.predict_all(all_pad)
    assert torch.isneginf(logits_all_pad[:, 0]).all()
    assert torch.equal(logits_all_pad[:, 1:], torch.zeros((2, 15)))

    (out_all_pad.sum() * 0.0).backward()
    for param in model.parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all()
    model.zero_grad(set_to_none=True)

    # Mixed batch: one active row and one all-pad row.
    mixed = torch.tensor([[0, 4, 9], [0, 0, 0]], dtype=torch.long)
    out_mixed = model(mixed)
    assert out_mixed.shape == (2, 3, 12)
    assert torch.equal(out_mixed[0, :1, :], torch.zeros((1, 12)))
    assert torch.equal(out_mixed[1], torch.zeros((3, 12)))
    out_mixed.sum().backward()
    for param in model.parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all()
    assert torch.equal(model.item_emb.weight.grad[0], torch.zeros(12))


def test_gru4rec_recommend_helper_masking_tiebreak_and_mode_restore() -> None:
    """Verify recommend() masks pad/full history, breaks ties deterministically, and restores mode."""
    model = GRU4Rec(num_items=6, max_seq_len=3, embedding_dim=8, hidden_dim=8, dropout=0.2)
    model.train()

    # Zero weights -> all logits equal 0.0 -> deterministic ascending item_id tie-break.
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()

    # History longer than max_seq_len=3: item 1 is truncated from sequence, yet still masked!
    recs = model.recommend(history=[0, 1, 2, 3, 4], top_k=5, exclude_seen=True)
    assert recs == [(5, 0.0), (6, 0.0)]
    assert model.training is True

    recs_unmasked = model.recommend(history=[1, 2], top_k=3, exclude_seen=False)
    assert recs_unmasked == [(1, 0.0), (2, 0.0), (3, 0.0)]


def test_gru4rec_cpu_and_cuda_forward_backward() -> None:
    """Verify finite forward/backward pass and pad zero preservation on CPU and CUDA."""
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for device in devices:
        torch.manual_seed(42)
        model = GRU4Rec(
            num_items=25,
            max_seq_len=10,
            embedding_dim=16,
            hidden_dim=16,
            num_layers=1,
            dropout=0.2,
            pad_id=0,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        input_ids = torch.tensor([[0, 0, 2, 5, 9], [1, 3, 7, 11, 15]], dtype=torch.long, device=device)
        pos_ids = torch.tensor([[0, 0, 5, 9, 12], [3, 7, 11, 15, 20]], dtype=torch.long, device=device)
        neg_ids = torch.tensor([[0, 0, 4, 6, 10], [2, 8, 12, 16, 21]], dtype=torch.long, device=device)

        use_amp = device.type == "cuda"
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            seq_repr = model(input_ids)
            pos_logits = model.score_items(seq_repr, pos_ids)
            neg_logits = model.score_items(seq_repr, neg_ids)
            valid_mask = pos_ids != 0
            loss = (
                torch.nn.functional.binary_cross_entropy_with_logits(
                    pos_logits[valid_mask],
                    torch.ones_like(pos_logits[valid_mask]),
                )
                + torch.nn.functional.binary_cross_entropy_with_logits(
                    neg_logits[valid_mask],
                    torch.zeros_like(neg_logits[valid_mask]),
                )
            )
        assert torch.isfinite(loss)
        loss.backward()
        for param in model.parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all()
        optimizer.step()
        assert torch.equal(model.item_emb.weight[0], torch.zeros(16, device=device))


def test_gru4rec_config_loads_cleanly() -> None:
    """Verify configs/gru4rec.yaml parses cleanly and matches required hyperparameters."""
    assert GRU4REC_CONFIG_PATH.is_file()
    with GRU4REC_CONFIG_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    expected = {
        "model_name": "gru4rec",
        "max_seq_len": 200,
        "embedding_dim": 128,
        "hidden_dim": 128,
        "num_layers": 1,
        "dropout": 0.2,
        "batch_size": 128,
        "learning_rate": 0.001,
        "optimizer": "adam",
        "max_epochs": 100,
        "patience": 10,
        "num_negatives": 1,
        "seed": 42,
        "use_amp": True,
        "eval_batch_size": 256,
    }
    assert isinstance(cfg, dict)
    for key, expected_val in expected.items():
        assert key in cfg
        assert cfg[key] == expected_val
