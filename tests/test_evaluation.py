# Project: CineNext AI — Team 39
# File: tests/test_evaluation.py
# Responsible Student: Quách Tú Mỹ
# Purpose: Unit tests for HR@10, NDCG@10, tie-breaking, history masking, and eval fairness

from collections.abc import Iterator
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pytest

from src.evaluation.compute_ranking_metrics import compute_ranking_metrics
from src.models.gru4rec import GRU4Rec
from src.models.popularity import PopularityRecommender
from src.models.sasrec import SASRec
from src.training.save_checkpoint import save_checkpoint

REPO_ROOT = Path(__file__).resolve().parent.parent
EVALUATE_SCRIPT = REPO_ROOT / "scripts" / "evaluate.py"


@pytest.fixture
def temp_dir() -> Iterator[Path]:
    """Create and clean up a temporary directory without shared basetemp permissions."""
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)



def test_compute_ranking_metrics_exact_values_and_cutoff() -> None:
    """Verify exact 1-indexed rank, HR@K cutoff, and 1/log2(rank + 1) NDCG values."""
    # Item scores for 1..12 (index 0 = -inf)
    scores = np.array(
        [-np.inf, 12.0, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
        dtype=np.float64,
    )

    assert compute_ranking_metrics(scores, target_item=1, top_k=10) == (1.0, 1.0, 1)

    hr2, ndcg2, rank2 = compute_ranking_metrics(scores, target_item=2, top_k=10)
    assert (hr2, rank2) == (1.0, 2)
    assert ndcg2 == pytest.approx(1.0 / math.log2(3))

    hr10, ndcg10, rank10 = compute_ranking_metrics(scores, target_item=10, top_k=10)
    assert (hr10, rank10) == (1.0, 10)
    assert ndcg10 == pytest.approx(1.0 / math.log2(11))

    assert compute_ranking_metrics(scores, target_item=11, top_k=10) == (0.0, 0.0, 11)
    assert compute_ranking_metrics(scores, target_item=4, top_k=3) == (0.0, 0.0, 4)


def test_compute_ranking_metrics_deterministic_tie_breaking() -> None:
    """Verify ties break deterministically by ascending item_id and ignore PAD_ID=0."""
    # Deliberately leave index 0 at 0.0 to ensure PAD_ID=0 never outranks item 1.
    tied_scores = np.array([0.0, 5.0, 5.0, 5.0, 5.0, 1.0], dtype=np.float64)

    assert compute_ranking_metrics(tied_scores, target_item=1, top_k=10) == (1.0, 1.0, 1)
    hr2, ndcg2, r2 = compute_ranking_metrics(tied_scores, target_item=2, top_k=10)
    assert (hr2, r2) == (1.0, 2)
    assert ndcg2 == pytest.approx(1.0 / math.log2(3))
    assert compute_ranking_metrics(tied_scores, target_item=4, top_k=10)[2] == 4
    assert compute_ranking_metrics(tied_scores, target_item=5, top_k=10)[2] == 5


def test_compute_ranking_metrics_validation_errors() -> None:
    """Verify invalid inputs, masked targets, and NaNs raise ValueError."""
    scores = np.array([-np.inf, 1.0, 2.0, -np.inf], dtype=np.float64)
    with pytest.raises(ValueError):
        compute_ranking_metrics(scores, target_item=0)
    with pytest.raises(ValueError):
        compute_ranking_metrics(scores, target_item=4)
    with pytest.raises(ValueError):
        compute_ranking_metrics(scores, target_item=3)
    with pytest.raises(ValueError):
        compute_ranking_metrics(scores, target_item=1, top_k=0)

    nan_scores = np.array([-np.inf, 1.0, np.nan, 3.0], dtype=np.float64)
    with pytest.raises(ValueError):
        compute_ranking_metrics(nan_scores, target_item=1)


def test_evaluate_cli_on_synthetic_checkpoints(temp_dir: Path) -> None:
    """Verify scripts/evaluate.py loads saved Popularity, GRU4Rec, and SASRec checkpoints on CPU."""
    data_dir = temp_dir / "data"
    data_dir.mkdir()
    splits = {
        "1": {"train": [1, 2, 3], "val": 4, "test": 5},
        "2": {"train": [2, 3, 4], "val": 5, "test": 1},
        "3": {"train": [1, 3, 5], "val": 2, "test": None},
    }
    item_mapping = {
        "pad_id": 0,
        "num_items": 5,
        "raw_to_id": {str(i): i for i in range(1, 6)},
        "id_to_raw": {str(i): i for i in range(1, 6)},
    }
    with (data_dir / "splits.json").open("w", encoding="utf-8") as f:
        json.dump(splits, f)
    with (data_dir / "item_mapping.json").open("w", encoding="utf-8") as f:
        json.dump(item_mapping, f)

    pop = PopularityRecommender().fit({u: e["train"] for u, e in splits.items()}, num_items=5)
    pop_ckpt = pop.save(temp_dir / "popularity.json")

    cfg = {
        "max_seq_len": 4,
        "embedding_dim": 8,
        "hidden_dim": 8,
        "num_layers": 1,
        "dropout": 0.1,
        "eval_batch_size": 2,
    }
    gru = GRU4Rec(num_items=5, max_seq_len=4, embedding_dim=8, hidden_dim=8)
    gru_ckpt = save_checkpoint(
        path=temp_dir / "gru4rec.pt",
        model_name="gru4rec",
        model=gru,
        config=cfg,
        num_items=5,
        seed=42,
        best_epoch=1,
        best_val_ndcg10=0.5,
        best_val_hr10=0.5,
    )

    sas_cfg = {**cfg, "num_heads": 2, "num_layers": 2}
    sas = SASRec(num_items=5, max_seq_len=4, embedding_dim=8, hidden_dim=8, num_heads=2, num_layers=2)
    sas_ckpt = save_checkpoint(
        path=temp_dir / "sasrec.pt",
        model_name="sasrec",
        model=sas,
        config=sas_cfg,
        num_items=5,
        seed=42,
        best_epoch=1,
        best_val_ndcg10=0.5,
        best_val_hr10=0.5,
    )

    out_path = temp_dir / "comparison.json"
    subprocess.run(
        [
            sys.executable,
            str(EVALUATE_SCRIPT),
            "--model",
            "all",
            "--split",
            "val",
            "--device",
            "cpu",
            "--gru4rec-checkpoint",
            str(gru_ckpt),
            "--sasrec-checkpoint",
            str(sas_ckpt),
            "--popularity-checkpoint",
            str(pop_ckpt),
            "--data-dir",
            str(data_dir),
            "--output",
            str(out_path),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    assert out_path.is_file()
    with out_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    assert payload["split_mode"] == "val"
    assert payload["device"] == "cpu"
    assert [row["model"] for row in payload["results"]] == ["popularity", "gru4rec", "sasrec"]
