# Project: CineNext AI — Team 39
# File: tests/test_training.py
# Responsible Student: Hoàng Ngọc So
# Purpose: Unit tests for seed, BCE loss, train_epoch, checkpoints, and train CLI smoke flow

from collections.abc import Iterator
import csv
import importlib.util
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import numpy as np
import pytest
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

from src.data.pad_sequence import pad_sequence
from src.data.sample_negatives import sample_negatives
from src.training.compute_bce_loss import compute_bce_loss
from src.training.load_checkpoint import load_checkpoint
from src.training.save_checkpoint import save_checkpoint
from src.training.sequence_dataset import SequenceDataset
from src.training.set_seed import set_seed
from src.training.train_epoch import train_epoch

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_SCRIPT = REPO_ROOT / "scripts" / "train.py"
EVALUATE_SCRIPT = REPO_ROOT / "scripts" / "evaluate.py"


@pytest.fixture
def temp_dir() -> Iterator[Path]:
    """Create and clean up a temporary directory without shared basetemp permissions."""
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


class _TinySeqModel(nn.Module):
    """Minimal sequence scoring model for unit-testing train_epoch and checkpoints."""

    def __init__(self, num_items: int, emb_dim: int = 8) -> None:
        super().__init__()
        self.item_emb = nn.Embedding(num_items + 1, emb_dim, padding_idx=0)
        self.proj = nn.Linear(emb_dim, emb_dim)

    def forward(self, input_ids: torch.LongTensor) -> torch.FloatTensor:
        return self.proj(self.item_emb(input_ids))

    def score_items(
        self,
        seq_repr: torch.FloatTensor,
        item_ids: torch.LongTensor,
    ) -> torch.FloatTensor:
        return (seq_repr * self.item_emb(item_ids)).sum(dim=-1)


def test_set_seed_reproducibility_and_validation() -> None:
    """Verify set_seed reproduces Python, NumPy, and PyTorch RNG outputs and rejects bad seeds."""
    set_seed(123)
    py_a = [random.random() for _ in range(3)]
    np_a = np.random.rand(4)
    torch_a = torch.rand(4)

    set_seed(123)
    py_b = [random.random() for _ in range(3)]
    np_b = np.random.rand(4)
    torch_b = torch.rand(4)

    assert py_a == py_b
    assert np.allclose(np_a, np_b)
    assert torch.allclose(torch_a, torch_b)

    with pytest.raises(ValueError):
        set_seed(-1)
    with pytest.raises(ValueError):
        set_seed(True)


def test_compute_bce_loss_exact_and_padding_mask() -> None:
    """Verify compute_bce_loss matches manual BCE over non-pad steps and blocks pad gradients."""
    pos_logits = torch.tensor([[100.0, 2.0, -1.0], [-100.0, 0.5, 1.5]], requires_grad=True)
    neg_logits = torch.tensor([[-100.0, -1.0, 0.5], [100.0, -0.5, -2.0]], requires_grad=True)
    pos_ids = torch.tensor([[0, 3, 4], [0, 5, 6]], dtype=torch.long)

    loss = compute_bce_loss(pos_logits, neg_logits, pos_ids, pad_id=0)
    valid_pos = torch.tensor([2.0, -1.0, 0.5, 1.5])
    valid_neg = torch.tensor([-1.0, 0.5, -0.5, -2.0])
    expected = F.binary_cross_entropy_with_logits(
        torch.cat([valid_pos, valid_neg]),
        torch.cat([torch.ones_like(valid_pos), torch.zeros_like(valid_neg)]),
    )
    assert torch.allclose(loss, expected)

    loss.backward()
    assert pos_logits.grad is not None and neg_logits.grad is not None
    assert pos_logits.grad[0, 0].item() == 0.0
    assert pos_logits.grad[1, 0].item() == 0.0
    assert neg_logits.grad[0, 0].item() == 0.0
    assert neg_logits.grad[1, 0].item() == 0.0

    with pytest.raises(ValueError):
        compute_bce_loss(pos_logits[:, :2], neg_logits, pos_ids)


def test_compute_bce_loss_zero_valid_token_guard() -> None:
    """Verify all-padding batches return finite 0.0 loss (never NaN) and allow backward()."""
    pos_logits = torch.randn((2, 4), requires_grad=True)
    neg_logits = torch.randn((2, 4), requires_grad=True)
    pos_ids = torch.zeros((2, 4), dtype=torch.long)

    loss = compute_bce_loss(pos_logits, neg_logits, pos_ids, pad_id=0)
    assert torch.isfinite(loss)
    assert loss.item() == 0.0
    loss.backward()
    assert pos_logits.grad is not None
    assert torch.all(pos_logits.grad == 0.0)


def test_train_epoch_cpu_and_loss_decrease() -> None:
    """Verify train_epoch runs cleanly with injected loss_fn and reduces loss on synthetic data."""
    set_seed(42)
    train_sequences = {
        "1": [1, 2, 3, 4],
        "2": [1, 2, 3, 4],
        "3": [5, 6, 7, 8],
        "4": [5, 6, 7, 8],
    }
    dataset = SequenceDataset(
        train_sequences=train_sequences,
        num_items=20,
        max_seq_len=5,
        pad_fn=pad_sequence,
        sample_neg_fn=sample_negatives,
        seed=42,
    )
    loader = DataLoader(dataset, batch_size=2, shuffle=False)
    model = _TinySeqModel(num_items=20, emb_dim=8)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

    first_stats = train_epoch(model, loader, optimizer, compute_bce_loss, device="cpu")
    assert set(first_stats.keys()) == {"train_loss", "num_batches", "epoch_sec", "gpu_mem_mb"}
    assert first_stats["num_batches"] == 2
    assert first_stats["gpu_mem_mb"] == 0.0
    assert np.isfinite(first_stats["train_loss"])

    last_stats = first_stats
    for _ in range(8):
        last_stats = train_epoch(model, loader, optimizer, compute_bce_loss, device="cpu")
    assert last_stats["train_loss"] < first_stats["train_loss"]


def test_train_epoch_rejects_non_finite_loss() -> None:
    """Verify train_epoch raises FloatingPointError when loss becomes NaN/inf."""
    dataset = SequenceDataset(
        train_sequences={"1": [1, 2, 3], "2": [4, 5, 6]},
        num_items=10,
        max_seq_len=4,
        pad_fn=pad_sequence,
        sample_neg_fn=sample_negatives,
        seed=42,
    )
    loader = DataLoader(dataset, batch_size=2)
    model = _TinySeqModel(num_items=10, emb_dim=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    def _nan_loss(pos_l: torch.Tensor, neg_l: torch.Tensor, pos_ids: torch.Tensor, pad_id: int) -> torch.Tensor:
        return pos_l.sum() * float("nan")

    with pytest.raises(FloatingPointError):
        train_epoch(model, loader, optimizer, _nan_loss, device="cpu")


def test_save_and_load_checkpoint_cpu_portable(temp_dir: Path) -> None:
    """Verify save_checkpoint stores CPU tensors and load_checkpoint validates schema."""
    model = _TinySeqModel(num_items=12, emb_dim=8)
    if torch.cuda.is_available():
        model = model.to("cuda:0")

    ckpt_path = temp_dir / "sub" / "tiny_seed42.pt"
    saved_path = save_checkpoint(
        path=ckpt_path,
        model_name="gru4rec",
        model=model,
        config={"embedding_dim": 8, "max_seq_len": 10},
        num_items=12,
        seed=42,
        best_epoch=3,
        best_val_ndcg10=0.456,
        best_val_hr10=0.789,
        pad_id=0,
    )
    assert saved_path == ckpt_path and ckpt_path.is_file()

    loaded = load_checkpoint(ckpt_path, map_location="cpu")
    assert loaded["model_name"] == "gru4rec"
    assert loaded["num_items"] == 12
    assert loaded["pad_id"] == 0
    assert loaded["seed"] == 42
    assert loaded["best_epoch"] == 3
    assert loaded["best_val_ndcg10"] == pytest.approx(0.456)
    assert loaded["best_val_hr10"] == pytest.approx(0.789)

    cpu_state = {k: v.cpu() for k, v in model.state_dict().items()}
    for key, tensor in loaded["model_state_dict"].items():
        assert tensor.device.type == "cpu"
        assert torch.equal(tensor, cpu_state[key])

    with pytest.raises(FileNotFoundError):
        load_checkpoint(temp_dir / "missing.pt")


def test_train_cli_one_batch_and_short_runs_on_synthetic_data(temp_dir: Path) -> None:
    """Verify scripts/train.py popularity, --one-batch, and short gru4rec flows without val/test leakage."""
    data_dir = temp_dir / "data"
    ckpt_dir = temp_dir / "checkpoints"
    exp_dir = temp_dir / "experiments"
    data_dir.mkdir()

    splits = {
        "1": {"train": [1, 2, 3, 4], "val": 5, "test": 6},
        "2": {"train": [2, 3, 4, 5], "val": 6, "test": 7},
        "3": {"train": [3, 4, 5, 6], "val": 7, "test": 8},
        "4": {"train": [4, 5, 6, 7], "val": 8, "test": 1},
        "5": {"train": [5, 6, 7, 8], "val": 1, "test": 2},
        "6": {"train": [6, 7, 8, 9], "val": 10, "test": None},
        "7": {"train": [7, 8, 9, 10], "val": 1, "test": 2},
    }
    item_mapping = {
        "pad_id": 0,
        "num_items": 10,
        "raw_to_id": {str(i): i for i in range(1, 11)},
        "id_to_raw": {str(i): i for i in range(1, 11)},
    }
    with (data_dir / "splits.json").open("w", encoding="utf-8") as f:
        json.dump(splits, f)
    with (data_dir / "item_mapping.json").open("w", encoding="utf-8") as f:
        json.dump(item_mapping, f)

    config_path = temp_dir / "gru4rec_test.yaml"
    with config_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "model_name": "gru4rec",
                "max_seq_len": 6,
                "embedding_dim": 8,
                "hidden_dim": 8,
                "num_layers": 1,
                "dropout": 0.1,
                "batch_size": 4,
                "learning_rate": 0.01,
                "optimizer": "adam",
                "max_epochs": 2,
                "patience": 2,
                "num_negatives": 1,
                "seed": 42,
                "use_amp": False,
                "eval_batch_size": 4,
            },
            f,
        )

    # 1) Popularity flow (val only by default)
    subprocess.run(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--model",
            "popularity",
            "--data-dir",
            str(data_dir),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--experiments-dir",
            str(exp_dir),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    assert (ckpt_dir / "popularity.json").is_file()
    with (exp_dir / "popularity_summary.json").open("r", encoding="utf-8") as f:
        pop_summary = json.load(f)
    assert "val_metrics" in pop_summary
    assert "test_metrics" not in pop_summary

    # 2) GRU4Rec --one-batch must NOT write gru4rec checkpoints or history CSV
    subprocess.run(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--model",
            "gru4rec",
            "--config",
            str(config_path),
            "--one-batch",
            "--run-id",
            "gru_smoke",
            "--data-dir",
            str(data_dir),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--experiments-dir",
            str(exp_dir),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    assert not (ckpt_dir / "gru_smoke.pt").exists()
    assert not (exp_dir / "gru_smoke_history.csv").exists()

    # 3) GRU4Rec 2-epoch run saves checkpoint, history CSV, and val-only summary JSON
    subprocess.run(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--model",
            "gru4rec",
            "--config",
            str(config_path),
            "--max-epochs",
            "2",
            "--run-id",
            "gru_run",
            "--data-dir",
            str(data_dir),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--experiments-dir",
            str(exp_dir),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    assert (ckpt_dir / "gru_run.pt").is_file()
    assert (exp_dir / "gru_run_history.csv").is_file()
    assert (exp_dir / "gru_run_summary.json").is_file()

    with (exp_dir / "gru_run_history.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert list(rows[0].keys()) == [
        "epoch",
        "train_loss",
        "val_hr10",
        "val_ndcg10",
        "epoch_sec",
        "gpu_mem_mb",
    ]
    with (exp_dir / "gru_run_summary.json").open("r", encoding="utf-8") as f:
        gru_summary = json.load(f)
    assert "val_metrics" in gru_summary
    assert "test_metrics" not in gru_summary


def test_sasrec_train_and_evaluate_all_cli_on_synthetic_data(temp_dir: Path) -> None:
    """Verify scripts/train.py --model sasrec, POSIX summary paths, and scripts/evaluate.py --model all."""
    spec = importlib.util.spec_from_file_location("train_cli_mod", TRAIN_SCRIPT)
    assert spec is not None and spec.loader is not None
    train_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_mod)
    assert train_mod._to_repo_relative_posix(REPO_ROOT / "checkpoints" / "sasrec_seed42.pt") == (
        "checkpoints/sasrec_seed42.pt"
    )

    data_dir = temp_dir / "data"
    ckpt_dir = temp_dir / "checkpoints"
    exp_dir = temp_dir / "experiments"
    data_dir.mkdir()

    splits = {
        "1": {"train": [1, 2, 3, 4], "val": 5, "test": 6},
        "2": {"train": [2, 3, 4, 5], "val": 6, "test": 7},
        "3": {"train": [3, 4, 5, 6], "val": 7, "test": 8},
        "4": {"train": [4, 5, 6, 7], "val": 8, "test": 1},
        "5": {"train": [5, 6, 7, 8], "val": 1, "test": 2},
        "6": {"train": [6, 7, 8, 9], "val": 10, "test": None},
    }
    item_mapping = {
        "pad_id": 0,
        "num_items": 10,
        "raw_to_id": {str(i): i for i in range(1, 11)},
        "id_to_raw": {str(i): i for i in range(1, 11)},
    }
    with (data_dir / "splits.json").open("w", encoding="utf-8") as f:
        json.dump(splits, f)
    with (data_dir / "item_mapping.json").open("w", encoding="utf-8") as f:
        json.dump(item_mapping, f)

    gru_cfg = temp_dir / "gru4rec.yaml"
    sas_cfg = temp_dir / "sasrec.yaml"
    with gru_cfg.open("w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "model_name": "gru4rec",
                "max_seq_len": 6,
                "embedding_dim": 8,
                "hidden_dim": 8,
                "num_layers": 1,
                "dropout": 0.1,
                "batch_size": 4,
                "learning_rate": 0.01,
                "optimizer": "adam",
                "max_epochs": 1,
                "patience": 2,
                "seed": 42,
                "use_amp": False,
                "eval_batch_size": 4,
            },
            f,
        )
    with sas_cfg.open("w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "model_name": "sasrec",
                "max_seq_len": 6,
                "embedding_dim": 8,
                "hidden_dim": 8,
                "num_heads": 2,
                "num_layers": 2,
                "dropout": 0.1,
                "batch_size": 4,
                "learning_rate": 0.01,
                "optimizer": "adam",
                "max_epochs": 2,
                "patience": 2,
                "seed": 42,
                "use_amp": False,
                "eval_batch_size": 4,
            },
            f,
        )

    # 1) SASRec --one-batch smoke test writes no permanent files
    subprocess.run(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--model",
            "sasrec",
            "--config",
            str(sas_cfg),
            "--one-batch",
            "--run-id",
            "sasrec_smoke",
            "--data-dir",
            str(data_dir),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--experiments-dir",
            str(exp_dir),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    assert not (ckpt_dir / "sasrec_smoke.pt").exists()
    assert not (exp_dir / "sasrec_smoke_history.csv").exists()

    # 2) Fit popularity + short GRU4Rec + 2-epoch SASRec
    subprocess.run(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--model",
            "popularity",
            "--data-dir",
            str(data_dir),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--experiments-dir",
            str(exp_dir),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    subprocess.run(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--model",
            "gru4rec",
            "--config",
            str(gru_cfg),
            "--max-epochs",
            "1",
            "--run-id",
            "gru_run",
            "--data-dir",
            str(data_dir),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--experiments-dir",
            str(exp_dir),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    subprocess.run(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--model",
            "sasrec",
            "--config",
            str(sas_cfg),
            "--max-epochs",
            "2",
            "--run-id",
            "sasrec_run",
            "--data-dir",
            str(data_dir),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--experiments-dir",
            str(exp_dir),
        ],
        check=True,
        cwd=REPO_ROOT,
    )

    assert (ckpt_dir / "sasrec_run.pt").is_file()
    assert (exp_dir / "sasrec_run_history.csv").is_file()
    with (exp_dir / "sasrec_run_summary.json").open("r", encoding="utf-8") as f:
        sas_summary = json.load(f)
    assert sas_summary["model_name"] == "sasrec"
    assert "\\" not in sas_summary["checkpoint_path"]
    assert "\\" not in sas_summary["history_path"]
    assert "val_metrics" in sas_summary
    assert "test_metrics" not in sas_summary

    # 3) Side-by-side 3-model evaluation via scripts/evaluate.py --model all
    cmp_out = exp_dir / "all_val.json"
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
            "--popularity-checkpoint",
            str(ckpt_dir / "popularity.json"),
            "--gru4rec-checkpoint",
            str(ckpt_dir / "gru_run.pt"),
            "--sasrec-checkpoint",
            str(ckpt_dir / "sasrec_run.pt"),
            "--data-dir",
            str(data_dir),
            "--output",
            str(cmp_out),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    with cmp_out.open("r", encoding="utf-8") as f:
        cmp_payload = json.load(f)
    assert [row["model"] for row in cmp_payload["results"]] == ["popularity", "gru4rec", "sasrec"]
    assert all(row["split"] == "val" and row["eligible_users"] == 6 for row in cmp_payload["results"])
