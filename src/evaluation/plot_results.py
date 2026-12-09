# Project: CineNext AI — Team 39
# File: src/evaluation/plot_results.py
# Responsible Student: Quách Tú Mỹ
# Purpose: Generate 300-DPI academic comparison, training, sweep, and error-analysis figures

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_COLORS = {
    "popularity": "#64748B",
    "gru4rec": "#2563EB",
    "sasrec": "#D97706",
}
_DISPLAY_NAMES = {
    "popularity": "Popularity",
    "gru4rec": "GRU4Rec",
    "sasrec": "SASRec",
}


def _to_repo_relative_posix(path: Path) -> str:
    """Return POSIX path relative to repository root when inside repo, else POSIX path."""
    repo_root = Path(__file__).resolve().parent.parent.parent
    resolved = path.resolve()
    try:
        return resolved.relative_to(repo_root).as_posix()
    except ValueError:
        return resolved.as_posix()


def _style_axis(ax: plt.Axes) -> None:
    """Apply clean academic grid and spine styling."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.3, zorder=0)


def _read_history_csv(path: Path) -> dict[int, tuple[float, float]]:
    """Read epoch -> (train_loss, val_ndcg10) mapping from a training history CSV."""
    rows: dict[int, tuple[float, float]] = {}
    with path.open("r", encoding="utf-8") as f:
        for record in csv.DictReader(f):
            epoch = int(record["epoch"])
            rows[epoch] = (float(record["train_loss"]), float(record["val_ndcg10"]))
    return rows


def _collect_seed_histories(exp_dir: Path, model_name: str) -> list[dict[int, tuple[float, float]]]:
    """Load available final-seed training histories, falling back to baseline seed42."""
    final_paths = sorted(exp_dir.glob(f"{model_name}_final_seed*_history.csv"))
    if final_paths:
        return [_read_history_csv(path) for path in final_paths]
    fallback = exp_dir / f"{model_name}_seed42_history.csv"
    if fallback.is_file():
        return [_read_history_csv(fallback)]
    return []


def _aggregate_epoch_curves(
    histories: list[dict[int, tuple[float, float]]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-epoch mean and std of train_loss and val_ndcg10 across seeds."""
    epochs = sorted({ep for hist in histories for ep in hist})
    loss_mean, loss_std, ndcg_mean, ndcg_std = [], [], [], []
    for ep in epochs:
        losses = [hist[ep][0] for hist in histories if ep in hist]
        ndcgs = [hist[ep][1] for hist in histories if ep in hist]
        loss_mean.append(float(np.mean(losses)))
        loss_std.append(float(np.std(losses, ddof=1)) if len(losses) > 1 else 0.0)
        ndcg_mean.append(float(np.mean(ndcgs)))
        ndcg_std.append(float(np.std(ndcgs, ddof=1)) if len(ndcgs) > 1 else 0.0)
    return (
        np.asarray(epochs, dtype=np.int64),
        np.asarray(loss_mean, dtype=np.float64),
        np.asarray(loss_std, dtype=np.float64),
        np.asarray(ndcg_mean, dtype=np.float64),
        np.asarray(ndcg_std, dtype=np.float64),
    )


def _plot_model_comparison(exp_dir: Path, out_path: Path) -> None:
    """Plot held-out test HR@10 and NDCG@10 grouped bar chart with mean ± std error bars."""
    with (exp_dir / "model_comparison.json").open("r", encoding="utf-8") as f:
        data: dict[str, Any] = json.load(f)

    summary_map = data["summary"]
    models = ["popularity", "gru4rec", "sasrec"]
    metrics = [("test_hr10", "HR@10"), ("test_ndcg10", "NDCG@10")]

    x = np.arange(len(metrics), dtype=np.float64)
    width = 0.24

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    _style_axis(ax)

    max_top = 0.0
    for idx, model_name in enumerate(models):
        entry = summary_map[model_name]
        means = [float(entry[f"{m}_mean"]) for m, _ in metrics]
        stds = [float(entry[f"{m}_std"]) for m, _ in metrics]
        offsets = x + (idx - 1) * width
        bars = ax.bar(
            offsets,
            means,
            width=width,
            yerr=stds,
            capsize=4,
            label=_DISPLAY_NAMES[model_name],
            color=_COLORS[model_name],
            edgecolor="#1E293B",
            linewidth=0.6,
            zorder=3,
        )
        for bar, mean_val, std_val in zip(bars, means, stds):
            top = mean_val + std_val
            max_top = max(max_top, top)
            label_text = f"{mean_val:.4f}" if std_val == 0 else f"{mean_val:.4f}\n±{std_val:.4f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                top + 0.004,
                label_text,
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="medium",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics], fontsize=10)
    ax.set_ylabel("Score (Higher is Better)", fontsize=10)
    ax.set_title("Held-Out Test Ranking Accuracy on MovieLens 1M (Mean ± Std)", fontsize=11, pad=10)
    ax.set_ylim(0.0, max(0.05, max_top * 1.24))
    ax.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_training_curves(exp_dir: Path, out_path: Path) -> None:
    """Plot 2-panel training BCE loss and validation NDCG@10 across epochs."""
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3))
    for ax in axes:
        _style_axis(ax)

    for model_name in ("gru4rec", "sasrec"):
        histories = _collect_seed_histories(exp_dir, model_name)
        if not histories:
            continue
        epochs, loss_m, loss_s, ndcg_m, ndcg_s = _aggregate_epoch_curves(histories)
        color = _COLORS[model_name]
        label = _DISPLAY_NAMES[model_name]
        if len(histories) > 1:
            label = f"{label} ({len(histories)} seeds)"

        axes[0].plot(epochs, loss_m, color=color, linewidth=1.9, label=label, zorder=3)
        axes[1].plot(epochs, ndcg_m, color=color, linewidth=1.9, label=label, zorder=3)
        if len(histories) > 1:
            axes[0].fill_between(epochs, loss_m - loss_s, loss_m + loss_s, color=color, alpha=0.16)
            axes[1].fill_between(epochs, ndcg_m - ndcg_s, ndcg_m + ndcg_s, color=color, alpha=0.16)

    axes[0].set_title("Training Sampled BCE Loss", fontsize=10.5)
    axes[0].set_xlabel("Epoch", fontsize=9.5)
    axes[0].set_ylabel("BCE Loss", fontsize=9.5)
    axes[0].legend(frameon=False, loc="upper right")

    axes[1].set_title("Validation NDCG@10", fontsize=10.5)
    axes[1].set_xlabel("Epoch", fontsize=9.5)
    axes[1].set_ylabel("Validation NDCG@10", fontsize=9.5)
    axes[1].legend(frameon=False, loc="lower right")

    fig.suptitle("Training Dynamics: GRU4Rec vs. SASRec on MovieLens 1M", fontsize=11.5, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_hyperparameter_sweep(exp_dir: Path, out_path: Path) -> None:
    """Plot 3-panel OFAT validation NDCG@10 sweep across L, D, and dropout."""
    with (exp_dir / "hyperparameter_sweep.json").open("r", encoding="utf-8") as f:
        sweep: dict[str, Any] = json.load(f)

    panels = [
        ("max_seq_len", "Max Sequence Length (L)", [50, 100, 200]),
        ("embedding_dim", "Embedding / Hidden Dim (D)", [32, 64, 128]),
        ("dropout", "Dropout Rate", [0.1, 0.2, 0.3]),
    ]

    all_ndcgs = [
        float(pt["val_ndcg10"])
        for model_name in ("gru4rec", "sasrec")
        for pts in sweep[f"{model_name}_ofat"].values()
        for pt in pts
    ]
    span = max(0.02, max(all_ndcgs) - min(all_ndcgs))

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.2), sharey=True)
    for ax, (param_key, xlabel, x_vals) in zip(axes, panels):
        _style_axis(ax)
        x_idx = np.arange(len(x_vals), dtype=np.float64)

        for model_name in ("gru4rec", "sasrec"):
            ofat_points = sweep[f"{model_name}_ofat"][param_key]
            by_val = {point["value"]: point for point in ofat_points}
            ndcgs = [float(by_val[v]["val_ndcg10"]) for v in x_vals]
            hrs = [float(by_val[v]["val_hr10"]) for v in x_vals]
            color = _COLORS[model_name]

            ax.plot(
                x_idx,
                ndcgs,
                marker="o",
                linewidth=2.0,
                markersize=6,
                color=color,
                label=_DISPLAY_NAMES[model_name],
                zorder=3,
            )
            dy = span * 0.08 if model_name == "sasrec" else -span * 0.14
            va = "bottom" if model_name == "sasrec" else "top"
            for xi, ndcg_val, hr_val in zip(x_idx, ndcgs, hrs):
                ax.text(
                    xi,
                    ndcg_val + dy,
                    f"{ndcg_val:.4f}\n(HR {hr_val:.3f})",
                    ha="center",
                    va=va,
                    fontsize=7.2,
                    color=color,
                )

        ax.set_xticks(x_idx)
        ax.set_xticklabels([str(v) for v in x_vals], fontsize=9)
        ax.set_xlim(-0.38, len(x_vals) - 0.62)
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_title(xlabel, fontsize=10)

    axes[0].set_ylabel("Validation NDCG@10", fontsize=10)
    y_min = max(0.0, min(all_ndcgs) - span * 0.45)
    y_max = max(all_ndcgs) + span * 0.45
    axes[0].set_ylim(y_min, y_max)
    axes[2].legend(frameon=False, loc="upper right")

    fig.suptitle(
        "Controlled OFAT Validation Sweep (Seed 42; Center: L=100, D=64, Dropout=0.2)",
        fontsize=11.5,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_error_analysis(exp_dir: Path, out_path: Path) -> None:
    """Plot 3-panel held-out test HR@10 breakdown by history length, popularity, and genre shift."""
    with (exp_dir / "error_analysis.json").open("r", encoding="utf-8") as f:
        analysis: dict[str, Any] = json.load(f)

    panels = [
        ("by_history_length", "History Length (Train)", ["short", "medium", "long"]),
        ("by_target_popularity", "Target Item Popularity Tier", ["head", "mid", "tail"]),
        ("by_genre_shift", "Genre Consistency vs. Shift", ["consistent_genre", "genre_shift"]),
    ]
    models = ["popularity", "gru4rec", "sasrec"]
    width = 0.25

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.5), sharey=True)
    max_hr = 0.0

    for ax, (section_key, title, bucket_keys) in zip(axes, panels):
        _style_axis(ax)
        section = analysis[section_key]
        x = np.arange(len(bucket_keys), dtype=np.float64)

        for idx, model_name in enumerate(models):
            vals = [float(section[b][model_name]["hr10"]) for b in bucket_keys]
            max_hr = max(max_hr, *vals)
            bars = ax.bar(
                x + (idx - 1) * width,
                vals,
                width=width,
                color=_COLORS[model_name],
                edgecolor="#1E293B",
                linewidth=0.5,
                label=_DISPLAY_NAMES[model_name],
                zorder=3,
            )
            for bar, val in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + 0.005,
                    f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    rotation=45,
                )

        tick_labels = [
            f"{section[b]['label']}\n(n={section[b]['user_count']})" for b in bucket_keys
        ]
        ax.set_xticks(x)
        ax.set_xticklabels(tick_labels, fontsize=8.3)
        ax.set_title(title, fontsize=10)

    axes[0].set_ylabel("Held-Out Test HR@10", fontsize=10)
    axes[0].set_ylim(0.0, max(0.1, max_hr * 1.24))
    axes[2].legend(frameon=False, loc="upper right")

    fig.suptitle(
        "Held-Out Test Error Analysis Across User History, Item Popularity, and Genre Continuity",
        fontsize=11.5,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_results(experiments_dir: str | Path, figures_dir: str | Path) -> list[str]:
    """Generate all 4 Phase 5 PNG figures at 300 DPI and return their repo-relative POSIX paths."""
    exp_dir = Path(experiments_dir)
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    outputs = [
        fig_dir / "model_comparison.png",
        fig_dir / "training_curves.png",
        fig_dir / "hyperparameter_sweep.png",
        fig_dir / "error_analysis.png",
    ]
    _plot_model_comparison(exp_dir, outputs[0])
    _plot_training_curves(exp_dir, outputs[1])
    _plot_hyperparameter_sweep(exp_dir, outputs[2])
    _plot_error_analysis(exp_dir, outputs[3])

    return [_to_repo_relative_posix(path) for path in outputs]
