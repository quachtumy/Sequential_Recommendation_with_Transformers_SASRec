# Project: CineNext AI — Team 39
# File: scripts/train.py
# Responsible Student: Hoàng Ngọc So
# Purpose: CLI training orchestrator for baseline and sequential recommendation models

import argparse
import csv
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.pad_sequence import pad_sequence
from src.data.sample_negatives import sample_negatives
from src.evaluation.evaluate_model import evaluate_model
from src.models.gru4rec import GRU4Rec
from src.models.popularity import PopularityRecommender
from src.models.sasrec import SASRec
from src.training.compute_bce_loss import compute_bce_loss
from src.training.load_checkpoint import load_checkpoint
from src.training.save_checkpoint import save_checkpoint
from src.training.sequence_dataset import SequenceDataset
from src.training.set_seed import set_seed
from src.training.train_epoch import train_epoch

_HISTORY_FIELDS = (
    "epoch",
    "train_loss",
    "val_hr10",
    "val_ndcg10",
    "epoch_sec",
    "gpu_mem_mb",
)


def _load_data_artifacts(data_dir: Path) -> tuple[dict[str, dict], dict[str, Any]]:
    """Load processed splits.json and item_mapping.json from data_dir."""
    with (data_dir / "splits.json").open("r", encoding="utf-8") as f:
        splits = json.load(f)
    with (data_dir / "item_mapping.json").open("r", encoding="utf-8") as f:
        item_mapping = json.load(f)
    return splits, item_mapping


def _write_history_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write epoch training and validation metrics to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write formatted JSON artifact to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _to_repo_relative_posix(path: Path) -> str:
    """Return a repo-relative POSIX path when inside REPO_ROOT, else POSIX path."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _build_neural_model(
    model_name: str,
    config: dict[str, Any],
    num_items: int,
    pad_id: int,
) -> nn.Module:
    """Instantiate GRU4Rec or SASRec from shared YAML configuration."""
    common_kwargs = {
        "num_items": num_items,
        "max_seq_len": int(config.get("max_seq_len", 100)),
        "embedding_dim": int(config.get("embedding_dim", 64)),
        "hidden_dim": int(config.get("hidden_dim", 64)),
        "num_layers": int(config.get("num_layers", 1 if model_name == "gru4rec" else 2)),
        "dropout": float(config.get("dropout", 0.2)),
        "pad_id": pad_id,
    }
    if model_name == "gru4rec":
        return GRU4Rec(**common_kwargs)
    if model_name == "sasrec":
        return SASRec(**common_kwargs, num_heads=int(config.get("num_heads", 2)))
    raise ValueError(f"Unsupported neural model: {model_name!r}")


def _run_popularity(args: argparse.Namespace) -> None:
    """Fit Popularity baseline strictly on training splits and evaluate on val (test if opt-in)."""
    splits, item_mapping = _load_data_artifacts(args.data_dir)
    num_items = int(item_mapping["num_items"])
    pad_id = int(item_mapping.get("pad_id", 0))
    train_sequences = {uid: entry["train"] for uid, entry in splits.items()}

    t_start = time.perf_counter()
    model = PopularityRecommender().fit(train_sequences, num_items=num_items, pad_id=pad_id)
    train_sec = float(time.perf_counter() - t_start)

    ckpt_path = model.save(args.checkpoint_dir / "popularity.json")
    val_metrics = evaluate_model(
        model=model,
        splits=splits,
        num_items=num_items,
        split_name="val",
        max_seq_len=100,
        device="cpu",
        pad_id=pad_id,
    )

    summary: dict[str, Any] = {
        "run_id": args.run_id or "popularity",
        "model_name": "popularity",
        "num_items": num_items,
        "pad_id": pad_id,
        "train_duration_sec": train_sec,
        "checkpoint_path": _to_repo_relative_posix(ckpt_path),
        "val_metrics": val_metrics,
    }
    if args.eval_test:
        summary["test_metrics"] = evaluate_model(
            model=model,
            splits=splits,
            num_items=num_items,
            split_name="test",
            max_seq_len=100,
            device="cpu",
            pad_id=pad_id,
        )

    summary_path = args.experiments_dir / "popularity_summary.json"
    _write_json(summary_path, summary)
    print(
        f"[Popularity] Saved {ckpt_path} | "
        f"val HR@10={val_metrics['hr10']:.4f}, NDCG@10={val_metrics['ndcg10']:.4f} "
        f"({val_metrics['eligible_users']}/{val_metrics['total_users']} users)"
    )


def _run_one_batch_smoke(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_amp: bool,
    pad_id: int,
) -> None:
    """Execute 1-batch forward, BCE loss, backward, and step without saving permanent outputs."""
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    batch = next(iter(dataloader))
    input_ids = batch["input_ids"].to(device)
    pos_ids = batch["pos_ids"].to(device)
    neg_ids = batch["neg_ids"].to(device)

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", enabled=use_amp):
        seq_repr = model(input_ids)
        pos_logits = model.score_items(seq_repr, pos_ids)
        neg_logits = model.score_items(seq_repr, neg_ids)
        loss = compute_bce_loss(pos_logits, neg_logits, pos_ids, pad_id=pad_id)

    if not torch.isfinite(loss):
        raise FloatingPointError(f"One-batch smoke test hit non-finite loss: {loss.item()}")

    if scaler.is_enabled():
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        optimizer.step()

    for name, param in model.named_parameters():
        if param.grad is not None and not torch.isfinite(param.grad).all():
            raise FloatingPointError(f"Non-finite gradient in parameter {name}")

    gpu_mem_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
        if device.type == "cuda"
        else 0.0
    )
    print(
        f"[One-Batch Smoke OK] device={device} | shape={tuple(input_ids.shape)} | "
        f"loss={loss.item():.6f} | amp={use_amp} | gpu_mem_mb={gpu_mem_mb:.2f}"
    )


def _run_neural_training(args: argparse.Namespace) -> None:
    """Train GRU4Rec or SASRec with early stopping on validation NDCG@10."""
    model_name = str(args.model)
    config_path = args.config or (REPO_ROOT / "configs" / f"{model_name}.yaml")
    with config_path.open("r", encoding="utf-8") as f:
        config: dict[str, Any] = yaml.safe_load(f)

    seed = int(args.seed if args.seed is not None else config.get("seed", 42))
    max_epochs = int(args.max_epochs if args.max_epochs is not None else config.get("max_epochs", 100))
    if args.max_seq_len is not None:
        config["max_seq_len"] = int(args.max_seq_len)
    if args.embedding_dim is not None:
        config["embedding_dim"] = int(args.embedding_dim)
    if args.hidden_dim is not None:
        config["hidden_dim"] = int(args.hidden_dim)
    if args.dropout is not None:
        config["dropout"] = float(args.dropout)

    patience = int(config.get("patience", 10))
    max_seq_len = int(config.get("max_seq_len", 100))
    batch_size = int(config.get("batch_size", 128))
    eval_batch_size = int(config.get("eval_batch_size", 256))
    learning_rate = float(config.get("learning_rate", 0.001))
    run_id = args.run_id or f"{model_name}_seed{seed}"

    config["seed"] = seed
    config["max_epochs"] = max_epochs

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(config.get("use_amp", True) and not args.no_amp and device.type == "cuda")

    splits, item_mapping = _load_data_artifacts(args.data_dir)
    num_items = int(item_mapping["num_items"])
    pad_id = int(item_mapping.get("pad_id", 0))
    train_sequences = {uid: entry["train"] for uid, entry in splits.items()}

    dataset = SequenceDataset(
        train_sequences=train_sequences,
        num_items=num_items,
        max_seq_len=max_seq_len,
        pad_fn=pad_sequence,
        sample_neg_fn=sample_negatives,
        seed=seed,
        pad_id=pad_id,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=(device.type == "cuda"),
        generator=torch.Generator().manual_seed(seed),
    )

    model = _build_neural_model(model_name, config, num_items, pad_id).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    if args.one_batch:
        dataset.set_epoch(0)
        _run_one_batch_smoke(model, dataloader, optimizer, device, use_amp, pad_id)
        return

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ckpt_path = args.checkpoint_dir / f"{run_id}.pt"
    history_path = args.experiments_dir / f"{run_id}_history.csv"
    summary_path = args.experiments_dir / f"{run_id}_summary.json"

    best_val_ndcg10 = -1.0
    best_val_hr10 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    peak_gpu_mem_mb = 0.0
    history_rows: list[dict[str, Any]] = []
    train_start = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        dataset.set_epoch(epoch - 1)
        epoch_stats = train_epoch(
            model=model,
            dataloader=dataloader,
            optimizer=optimizer,
            loss_fn=compute_bce_loss,
            device=device,
            scaler=scaler,
            use_amp=use_amp,
            pad_id=pad_id,
        )
        val_metrics = evaluate_model(
            model=model,
            splits=splits,
            num_items=num_items,
            split_name="val",
            max_seq_len=max_seq_len,
            device=device,
            batch_size=eval_batch_size,
            pad_id=pad_id,
        )

        peak_gpu_mem_mb = max(peak_gpu_mem_mb, float(epoch_stats["gpu_mem_mb"]))
        row = {
            "epoch": epoch,
            "train_loss": round(float(epoch_stats["train_loss"]), 6),
            "val_hr10": round(float(val_metrics["hr10"]), 6),
            "val_ndcg10": round(float(val_metrics["ndcg10"]), 6),
            "epoch_sec": round(float(epoch_stats["epoch_sec"]), 3),
            "gpu_mem_mb": round(float(epoch_stats["gpu_mem_mb"]), 2),
        }
        history_rows.append(row)
        _write_history_csv(history_path, history_rows)

        val_hr10 = float(val_metrics["hr10"])
        val_ndcg10 = float(val_metrics["ndcg10"])
        improved = (val_ndcg10, val_hr10) > (best_val_ndcg10, best_val_hr10)
        if improved:
            best_val_ndcg10 = val_ndcg10
            best_val_hr10 = val_hr10
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(
                path=ckpt_path,
                model_name=model_name,
                model=model,
                config=config,
                num_items=num_items,
                seed=seed,
                best_epoch=best_epoch,
                best_val_ndcg10=best_val_ndcg10,
                best_val_hr10=best_val_hr10,
                pad_id=pad_id,
            )
        else:
            epochs_without_improvement += 1

        print(
            f"[{run_id}] Epoch {epoch:03d}/{max_epochs:03d} | "
            f"loss={epoch_stats['train_loss']:.4f} | "
            f"val_HR@10={val_hr10:.4f} | val_NDCG@10={val_ndcg10:.4f} | "
            f"best_ep={best_epoch:03d} | {epoch_stats['epoch_sec']:.2f}s | "
            f"VRAM={epoch_stats['gpu_mem_mb']:.1f}MB"
        )

        if epochs_without_improvement >= patience:
            print(f"[{run_id}] Early stopping triggered at epoch {epoch} (patience={patience}).")
            break

    train_duration_sec = float(time.perf_counter() - train_start)

    # Reload best checkpoint to verify disk persistence and compute final metrics.
    best_ckpt = load_checkpoint(ckpt_path, map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    final_val_metrics = evaluate_model(
        model=model,
        splits=splits,
        num_items=num_items,
        split_name="val",
        max_seq_len=max_seq_len,
        device=device,
        batch_size=eval_batch_size,
        pad_id=pad_id,
    )

    summary: dict[str, Any] = {
        "run_id": run_id,
        "model_name": model_name,
        "config": config,
        "seed": seed,
        "device": str(device),
        "use_amp": use_amp,
        "best_epoch": best_epoch,
        "epochs_ran": len(history_rows),
        "best_val_hr10": float(final_val_metrics["hr10"]),
        "best_val_ndcg10": float(final_val_metrics["ndcg10"]),
        "train_duration_sec": train_duration_sec,
        "peak_gpu_mem_mb": peak_gpu_mem_mb,
        "checkpoint_path": _to_repo_relative_posix(ckpt_path),
        "history_path": _to_repo_relative_posix(history_path),
        "val_metrics": final_val_metrics,
    }
    if args.eval_test:
        summary["test_metrics"] = evaluate_model(
            model=model,
            splits=splits,
            num_items=num_items,
            split_name="test",
            max_seq_len=max_seq_len,
            device=device,
            batch_size=eval_batch_size,
            pad_id=pad_id,
        )

    _write_json(summary_path, summary)
    print(
        f"[{run_id}] Training complete in {train_duration_sec:.2f}s | "
        f"best_epoch={best_epoch} | val HR@10={final_val_metrics['hr10']:.4f} | "
        f"val NDCG@10={final_val_metrics['ndcg10']:.4f}"
    )


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for model training."""
    parser = argparse.ArgumentParser(description="Train CineNext AI models.")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["popularity", "gru4rec", "sasrec"],
        help="Model to train.",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override.")
    parser.add_argument("--max-epochs", type=int, default=None, help="Max epochs override.")
    parser.add_argument("--max-seq-len", type=int, default=None, help="Max sequence length override.")
    parser.add_argument("--embedding-dim", type=int, default=None, help="Embedding dimension override.")
    parser.add_argument("--hidden-dim", type=int, default=None, help="Hidden dimension override.")
    parser.add_argument("--dropout", type=float, default=None, help="Dropout rate override.")
    parser.add_argument(
        "--one-batch",
        action="store_true",
        help="Run a single training batch smoke test and exit without saving checkpoints.",
    )
    parser.add_argument("--run-id", type=str, default=None, help="Run identifier.")
    parser.add_argument(
        "--eval-test",
        action="store_true",
        help="Opt-in evaluation on held-out test split (keep disabled until Phase 5).",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable CUDA mixed precision even if enabled in config.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data" / "processed",
        help="Processed data directory.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=REPO_ROOT / "checkpoints",
        help="Directory to save model checkpoints.",
    )
    parser.add_argument(
        "--experiments-dir",
        type=Path,
        default=REPO_ROOT / "experiments",
        help="Directory to save training histories and summaries.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Parse CLI arguments and dispatch training workflow."""
    args = build_parser().parse_args(argv)
    if args.model == "popularity":
        _run_popularity(args)
    else:
        _run_neural_training(args)


if __name__ == "__main__":
    main()
