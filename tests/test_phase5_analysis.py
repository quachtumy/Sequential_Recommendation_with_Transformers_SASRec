# Project: CineNext AI — Team 39
# File: tests/test_phase5_analysis.py
# Responsible Student: Quách Tú Mỹ
# Purpose: Unit tests for error analysis, 300-DPI figure plotting, and train CLI hyperparameter overrides

import ast
from collections.abc import Iterator
import csv
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

import pytest
import yaml

from src.evaluation.plot_results import plot_results
from src.training.load_checkpoint import load_checkpoint

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_SCRIPT = REPO_ROOT / "scripts" / "train.py"


@pytest.fixture
def temp_dir() -> Iterator[Path]:
    """Create and clean up a temporary directory without shared basetemp permissions."""
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


def test_phase5_single_job_modules_have_zero_src_imports() -> None:
    """Verify analyze_errors.py and plot_results.py have zero imports from src/."""
    for rel_path in ("src/evaluation/analyze_errors.py", "src/evaluation/plot_results.py"):
        tree = ast.parse((REPO_ROOT / rel_path).read_text(encoding="utf-8"))
        src_imports = [
            ast.dump(node)
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom)) and "src" in ast.dump(node)
        ]
        assert src_imports == [], f"Unexpected src import in {rel_path}: {src_imports}"


def test_plot_results_creates_four_nonempty_pngs(temp_dir: Path) -> None:
    """Verify plot_results reads experiment artifacts and saves 4 non-empty 300-DPI PNGs."""
    exp_dir = temp_dir / "experiments"
    fig_dir = temp_dir / "figures"
    exp_dir.mkdir()

    comparison = {
        "summary": {
            "popularity": {"test_hr10_mean": 0.04, "test_hr10_std": 0.0, "test_ndcg10_mean": 0.02, "test_ndcg10_std": 0.0},
            "gru4rec": {"test_hr10_mean": 0.17, "test_hr10_std": 0.004, "test_ndcg10_mean": 0.085, "test_ndcg10_std": 0.002},
            "sasrec": {"test_hr10_mean": 0.24, "test_hr10_std": 0.005, "test_ndcg10_mean": 0.125, "test_ndcg10_std": 0.003},
        }
    }
    (exp_dir / "model_comparison.json").write_text(json.dumps(comparison), encoding="utf-8")

    for model_name, base_loss, base_ndcg in (("gru4rec", 0.55, 0.04), ("sasrec", 0.50, 0.06)):
        for seed, offset in ((42, 0.0), (123, 0.005)):
            with (exp_dir / f"{model_name}_final_seed{seed}_history.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f, fieldnames=["epoch", "train_loss", "val_hr10", "val_ndcg10", "epoch_sec", "gpu_mem_mb"]
                )
                writer.writeheader()
                for ep in (1, 2, 3):
                    writer.writerow(
                        {
                            "epoch": ep,
                            "train_loss": base_loss - 0.05 * ep,
                            "val_hr10": base_ndcg * 2 + 0.01 * ep,
                            "val_ndcg10": base_ndcg + 0.01 * ep + offset,
                            "epoch_sec": 1.0,
                            "gpu_mem_mb": 50.0,
                        }
                    )

    sweep = {
        "gru4rec_ofat": {
            "max_seq_len": [{"value": 50, "val_ndcg10": 0.080, "val_hr10": 0.16}, {"value": 100, "val_ndcg10": 0.085, "val_hr10": 0.17}, {"value": 200, "val_ndcg10": 0.082, "val_hr10": 0.165}],
            "embedding_dim": [{"value": 32, "val_ndcg10": 0.078, "val_hr10": 0.155}, {"value": 64, "val_ndcg10": 0.085, "val_hr10": 0.17}, {"value": 128, "val_ndcg10": 0.084, "val_hr10": 0.168}],
            "dropout": [{"value": 0.1, "val_ndcg10": 0.083, "val_hr10": 0.167}, {"value": 0.2, "val_ndcg10": 0.085, "val_hr10": 0.17}, {"value": 0.3, "val_ndcg10": 0.081, "val_hr10": 0.162}],
        },
        "sasrec_ofat": {
            "max_seq_len": [{"value": 50, "val_ndcg10": 0.118, "val_hr10": 0.23}, {"value": 100, "val_ndcg10": 0.127, "val_hr10": 0.245}, {"value": 200, "val_ndcg10": 0.129, "val_hr10": 0.248}],
            "embedding_dim": [{"value": 32, "val_ndcg10": 0.115, "val_hr10": 0.22}, {"value": 64, "val_ndcg10": 0.127, "val_hr10": 0.245}, {"value": 128, "val_ndcg10": 0.124, "val_hr10": 0.240}],
            "dropout": [{"value": 0.1, "val_ndcg10": 0.123, "val_hr10": 0.238}, {"value": 0.2, "val_ndcg10": 0.127, "val_hr10": 0.245}, {"value": 0.3, "val_ndcg10": 0.122, "val_hr10": 0.235}],
        },
    }
    (exp_dir / "hyperparameter_sweep.json").write_text(json.dumps(sweep), encoding="utf-8")

    analysis = {
        "by_history_length": {
            "short": {"label": "Short (<50)", "user_count": 100, "popularity": {"hr10": 0.04}, "gru4rec": {"hr10": 0.15}, "sasrec": {"hr10": 0.22}},
            "medium": {"label": "Medium (50-149)", "user_count": 200, "popularity": {"hr10": 0.04}, "gru4rec": {"hr10": 0.17}, "sasrec": {"hr10": 0.25}},
            "long": {"label": "Long (>=150)", "user_count": 300, "popularity": {"hr10": 0.03}, "gru4rec": {"hr10": 0.18}, "sasrec": {"hr10": 0.26}},
        },
        "by_target_popularity": {
            "head": {"label": "Head (Top 10%)", "user_count": 350, "popularity": {"hr10": 0.08}, "gru4rec": {"hr10": 0.26}, "sasrec": {"hr10": 0.34}},
            "mid": {"label": "Mid (Next 30%)", "user_count": 180, "popularity": {"hr10": 0.01}, "gru4rec": {"hr10": 0.09}, "sasrec": {"hr10": 0.16}},
            "tail": {"label": "Tail (Bottom 60%)", "user_count": 70, "popularity": {"hr10": 0.0}, "gru4rec": {"hr10": 0.02}, "sasrec": {"hr10": 0.05}},
        },
        "by_genre_shift": {
            "consistent_genre": {"label": "Consistent Genre", "user_count": 450, "popularity": {"hr10": 0.045}, "gru4rec": {"hr10": 0.19}, "sasrec": {"hr10": 0.27}},
            "genre_shift": {"label": "Genre Shift", "user_count": 150, "popularity": {"hr10": 0.03}, "gru4rec": {"hr10": 0.11}, "sasrec": {"hr10": 0.16}},
        },
    }
    (exp_dir / "error_analysis.json").write_text(json.dumps(analysis), encoding="utf-8")

    generated = plot_results(exp_dir, fig_dir)
    expected_names = {
        "model_comparison.png",
        "training_curves.png",
        "hyperparameter_sweep.png",
        "error_analysis.png",
    }
    assert {Path(p).name for p in generated} == expected_names
    for fname in expected_names:
        fpath = fig_dir / fname
        assert fpath.is_file()
        assert fpath.stat().st_size > 10_000


def test_train_cli_hyperparameter_overrides(temp_dir: Path) -> None:
    """Verify scripts/train.py --max-seq-len, --embedding-dim, --hidden-dim, --dropout overrides."""
    data_dir = temp_dir / "data"
    ckpt_dir = temp_dir / "checkpoints"
    exp_dir = temp_dir / "experiments"
    data_dir.mkdir()

    splits = {
        "1": {"train": [1, 2, 3, 4], "val": 5, "test": 6},
        "2": {"train": [2, 3, 4, 5], "val": 6, "test": 7},
        "3": {"train": [3, 4, 5, 6], "val": 7, "test": 8},
        "4": {"train": [4, 5, 6, 7], "val": 8, "test": 1},
    }
    item_mapping = {
        "pad_id": 0,
        "num_items": 8,
        "raw_to_id": {str(i): i for i in range(1, 9)},
        "id_to_raw": {str(i): i for i in range(1, 9)},
    }
    (data_dir / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
    (data_dir / "item_mapping.json").write_text(json.dumps(item_mapping), encoding="utf-8")

    cfg_path = temp_dir / "sasrec.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "model_name": "sasrec",
                "max_seq_len": 100,
                "embedding_dim": 64,
                "hidden_dim": 64,
                "num_heads": 2,
                "num_layers": 2,
                "dropout": 0.2,
                "batch_size": 4,
                "learning_rate": 0.01,
                "optimizer": "adam",
                "max_epochs": 1,
                "patience": 2,
                "seed": 42,
                "use_amp": False,
                "eval_batch_size": 4,
            }
        ),
        encoding="utf-8",
    )

    subprocess.run(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--model",
            "sasrec",
            "--config",
            str(cfg_path),
            "--max-epochs",
            "1",
            "--max-seq-len",
            "12",
            "--embedding-dim",
            "16",
            "--hidden-dim",
            "16",
            "--dropout",
            "0.3",
            "--run-id",
            "sasrec_override_test",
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

    ckpt = load_checkpoint(ckpt_dir / "sasrec_override_test.pt", map_location="cpu")
    assert ckpt["config"]["max_seq_len"] == 12
    assert ckpt["config"]["embedding_dim"] == 16
    assert ckpt["config"]["hidden_dim"] == 16
    assert ckpt["config"]["dropout"] == pytest.approx(0.3)

    summary = json.loads((exp_dir / "sasrec_override_test_summary.json").read_text(encoding="utf-8"))
    assert summary["config"]["max_seq_len"] == 12
    assert summary["config"]["embedding_dim"] == 16
    assert summary["config"]["dropout"] == pytest.approx(0.3)
    assert "test_metrics" not in summary


def test_sweep_keeps_original_center_with_tuned_configs(
    temp_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_sweep = runpy.run_path(str(REPO_ROOT / "scripts" / "run_experiments.py"))["run_sweep_stage"]
    (temp_dir / "sasrec_seed42_summary.json").write_text(
        json.dumps({"config": {"max_seq_len": 200, "embedding_dim": 128}}), encoding="utf-8"
    )
    launched = []

    def simulate_training(command, *, check, cwd):
        launched.append(command)
        flags = dict(zip(command[2::2], command[3::2]))
        assert "--eval-test" not in command
        config = {
            "max_seq_len": int(flags["--max-seq-len"]),
            "embedding_dim": int(flags["--embedding-dim"]),
            "hidden_dim": int(flags["--hidden-dim"]),
            "dropout": float(flags["--dropout"]),
        }
        run_id = flags["--run-id"]
        score = (config["max_seq_len"] + config["embedding_dim"]) / 1000
        score -= abs(config["dropout"] - 0.2) / 10
        summary = {
            "config": config,
            "model_name": flags["--model"],
            "run_id": run_id,
            "best_epoch": 1,
            "epochs_ran": 1,
            "best_val_hr10": score,
            "best_val_ndcg10": score,
            "train_duration_sec": 1,
            "peak_gpu_mem_mb": 0,
        }
        (temp_dir / f"{run_id}_summary.json").write_text(json.dumps(summary), encoding="utf-8")

    monkeypatch.setattr(subprocess, "run", simulate_training)
    result = run_sweep(REPO_ROOT / "configs", temp_dir, temp_dir, temp_dir)
    expected = [
        (100, 64, 64, 0.2), (50, 64, 64, 0.2), (200, 64, 64, 0.2),
        (100, 32, 32, 0.2), (100, 128, 128, 0.2),
        (100, 64, 64, 0.1), (100, 64, 64, 0.3), (200, 128, 128, 0.2),
    ]
    for model in ("sasrec", "gru4rec"):
        rows = [row for row in result["runs"] if row["model"] == model]
        settings = [(r["max_seq_len"], r["embedding_dim"], r["hidden_dim"], r["dropout"]) for r in rows]
        assert settings == expected
    assert len(launched) == 16
    assert run_sweep(REPO_ROOT / "configs", temp_dir, temp_dir, temp_dir) == result
    assert len(launched) == 16
