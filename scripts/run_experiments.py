# Project: CineNext AI — Team 39
# File: scripts/run_experiments.py
# Responsible Student: Hoàng Ngọc So
# Purpose: Resumable sequential Single-GPU orchestrator for sweeps, multi-seed runs, analysis, and plots

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.pad_sequence import pad_sequence
from src.evaluation.analyze_errors import analyze_errors
from src.evaluation.compute_ranking_metrics import compute_ranking_metrics
from src.evaluation.evaluate_model import evaluate_model
from src.evaluation.plot_results import plot_results
from src.models.gru4rec import GRU4Rec
from src.models.popularity import PopularityRecommender
from src.models.sasrec import SASRec
from src.training.load_checkpoint import load_checkpoint

TRAIN_SCRIPT = REPO_ROOT / "scripts" / "train.py"
_SEEDS = (42, 123, 2026)

_SWEEP_CSV_FIELDS = (
    "model",
    "run_id",
    "sweep_axis",
    "max_seq_len",
    "embedding_dim",
    "hidden_dim",
    "dropout",
    "best_epoch",
    "epochs_ran",
    "val_hr10",
    "val_ndcg10",
    "train_duration_sec",
    "peak_gpu_mem_mb",
    "is_winner",
)

_COMPARISON_CSV_FIELDS = (
    "row_type",
    "model",
    "seed",
    "run_id",
    "best_epoch",
    "val_hr10",
    "val_hr10_std",
    "val_ndcg10",
    "val_ndcg10_std",
    "test_hr10",
    "test_hr10_std",
    "test_ndcg10",
    "test_ndcg10_std",
    "cpu_ms_per_user",
    "eligible_test_users",
    "excluded_test_unseen",
    "test_coverage_pct",
)


def _to_repo_relative_posix(path: Path) -> str:
    """Return POSIX path relative to REPO_ROOT when inside repo, else POSIX path."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write formatted JSON artifact to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    """Write CSV table cleanly with fixed field order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _load_summary(path: Path) -> dict[str, Any]:
    """Load a saved experiment summary JSON."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _run_train_cli(
    model_name: str,
    config_path: Path,
    seed: int,
    run_id: str,
    data_dir: Path,
    checkpoint_dir: Path,
    experiments_dir: Path,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run scripts/train.py unless a saved summary matches the requested overrides."""
    summary_path = experiments_dir / f"{run_id}_summary.json"
    if summary_path.is_file():
        summary = _load_summary(summary_path)
        saved_config = summary["config"]
        if all(saved_config.get(key) == value for key, value in (overrides or {}).items()):
            print(f"[Resume] Reusing existing {summary_path.name}", flush=True)
            return summary

    cmd = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--model",
        model_name,
        "--config",
        str(config_path),
        "--seed",
        str(seed),
        "--run-id",
        run_id,
        "--data-dir",
        str(data_dir),
        "--checkpoint-dir",
        str(checkpoint_dir),
        "--experiments-dir",
        str(experiments_dir),
    ]
    if overrides:
        if "max_seq_len" in overrides:
            cmd.extend(["--max-seq-len", str(overrides["max_seq_len"])])
        if "embedding_dim" in overrides:
            cmd.extend(["--embedding-dim", str(overrides["embedding_dim"])])
        if "hidden_dim" in overrides:
            cmd.extend(["--hidden-dim", str(overrides["hidden_dim"])])
        if "dropout" in overrides:
            cmd.extend(["--dropout", str(overrides["dropout"])])

    print(f"[Run] Launching {run_id} ({model_name}, seed={seed}, overrides={overrides or {}})", flush=True)
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)
    return _load_summary(summary_path)


def _summary_to_sweep_row(
    summary: dict[str, Any],
    sweep_axis: str,
    is_winner: bool = False,
) -> dict[str, Any]:
    """Convert a training summary JSON into a flat OFAT sweep table record."""
    cfg = summary["config"]
    return {
        "model": summary["model_name"],
        "run_id": summary["run_id"],
        "sweep_axis": sweep_axis,
        "max_seq_len": int(cfg["max_seq_len"]),
        "embedding_dim": int(cfg["embedding_dim"]),
        "hidden_dim": int(cfg["hidden_dim"]),
        "dropout": float(cfg["dropout"]),
        "best_epoch": int(summary["best_epoch"]),
        "epochs_ran": int(summary["epochs_ran"]),
        "val_hr10": float(summary["best_val_hr10"]),
        "val_ndcg10": float(summary["best_val_ndcg10"]),
        "train_duration_sec": float(summary["train_duration_sec"]),
        "peak_gpu_mem_mb": float(summary["peak_gpu_mem_mb"]),
        "is_winner": is_winner,
    }


def _sweep_one_model(
    model_name: str,
    config_path: Path,
    data_dir: Path,
    checkpoint_dir: Path,
    experiments_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Run controlled OFAT validation sweeps for one model (strictly val-only)."""
    # Keep the sweep centered on the original baseline even when the YAML is tuned.
    center = {"max_seq_len": 100, "embedding_dim": 64, "hidden_dim": 64, "dropout": 0.2}
    center_summary = _run_train_cli(
        model_name=model_name,
        config_path=config_path,
        seed=42,
        run_id=f"{model_name}_seed42",
        data_dir=data_dir,
        checkpoint_dir=checkpoint_dir,
        experiments_dir=experiments_dir,
        overrides=center,
    )
    center_row = _summary_to_sweep_row(center_summary, sweep_axis="center")

    ofat_specs = [
        ("max_seq_len", f"{model_name}_sweep_L50", {"max_seq_len": 50}),
        ("max_seq_len", f"{model_name}_sweep_L200", {"max_seq_len": 200}),
        ("embedding_dim", f"{model_name}_sweep_D32", {"embedding_dim": 32, "hidden_dim": 32}),
        ("embedding_dim", f"{model_name}_sweep_D128", {"embedding_dim": 128, "hidden_dim": 128}),
        ("dropout", f"{model_name}_sweep_drop01", {"dropout": 0.1}),
        ("dropout", f"{model_name}_sweep_drop03", {"dropout": 0.3}),
    ]

    all_rows = [center_row]
    ofat_summaries: dict[str, dict[str, Any]] = {}
    for _, run_id, overrides in ofat_specs:
        ofat_summaries[run_id] = _run_train_cli(
            model_name=model_name,
            config_path=config_path,
            seed=42,
            run_id=run_id,
            data_dir=data_dir,
            checkpoint_dir=checkpoint_dir,
            experiments_dir=experiments_dir,
            overrides={**center, **overrides},
        )

    for axis, run_id, _ in ofat_specs:
        all_rows.append(_summary_to_sweep_row(ofat_summaries[run_id], sweep_axis=axis))

    def _point(row: dict[str, Any], value: int | float) -> dict[str, Any]:
        return {
            "value": value,
            "run_id": row["run_id"],
            "val_hr10": row["val_hr10"],
            "val_ndcg10": row["val_ndcg10"],
            "best_epoch": row["best_epoch"],
        }

    row_by_id = {row["run_id"]: row for row in all_rows}
    ofat_grouped = {
        "max_seq_len": [
            _point(row_by_id[f"{model_name}_sweep_L50"], 50),
            _point(center_row, center_row["max_seq_len"]),
            _point(row_by_id[f"{model_name}_sweep_L200"], 200),
        ],
        "embedding_dim": [
            _point(row_by_id[f"{model_name}_sweep_D32"], 32),
            _point(center_row, center_row["embedding_dim"]),
            _point(row_by_id[f"{model_name}_sweep_D128"], 128),
        ],
        "dropout": [
            _point(row_by_id[f"{model_name}_sweep_drop01"], 0.1),
            _point(center_row, center_row["dropout"]),
            _point(row_by_id[f"{model_name}_sweep_drop03"], 0.3),
        ],
    }

    center_ndcg = float(center_row["val_ndcg10"])
    best_per_axis: dict[str, dict[str, Any]] = {}
    improved_axes = 0
    for axis, pts in ofat_grouped.items():
        axis_best = max(pts, key=lambda p: (p["val_ndcg10"], p["val_hr10"]))
        best_per_axis[axis] = axis_best
        center_val = center_row[axis]
        if axis_best["value"] != center_val and float(axis_best["val_ndcg10"]) > center_ndcg:
            improved_axes += 1

    if improved_axes > 1:
        combined_overrides = {
            "max_seq_len": int(best_per_axis["max_seq_len"]["value"]),
            "embedding_dim": int(best_per_axis["embedding_dim"]["value"]),
            "hidden_dim": int(best_per_axis["embedding_dim"]["value"]),
            "dropout": float(best_per_axis["dropout"]["value"]),
        }
        combined_summary = _run_train_cli(
            model_name=model_name,
            config_path=config_path,
            seed=42,
            run_id=f"{model_name}_sweep_combined",
            data_dir=data_dir,
            checkpoint_dir=checkpoint_dir,
            experiments_dir=experiments_dir,
            overrides=combined_overrides,
        )
        all_rows.append(_summary_to_sweep_row(combined_summary, sweep_axis="combined"))

    winner = max(all_rows, key=lambda r: (r["val_ndcg10"], r["val_hr10"]))
    for row in all_rows:
        row["is_winner"] = row["run_id"] == winner["run_id"]

    winner_info = {
        "run_id": winner["run_id"],
        "max_seq_len": winner["max_seq_len"],
        "embedding_dim": winner["embedding_dim"],
        "hidden_dim": winner["hidden_dim"],
        "dropout": winner["dropout"],
        "val_hr10": winner["val_hr10"],
        "val_ndcg10": winner["val_ndcg10"],
        "best_epoch": winner["best_epoch"],
        "improved_axes_count": improved_axes,
        "ran_combined_check": improved_axes > 1,
    }
    return all_rows, ofat_grouped, winner_info


def run_sweep_stage(
    configs_dir: Path,
    data_dir: Path,
    checkpoint_dir: Path,
    experiments_dir: Path,
) -> dict[str, Any]:
    """Execute Stage 1 OFAT validation sweeps for SASRec and GRU4Rec."""
    sas_rows, sas_ofat, sas_winner = _sweep_one_model(
        "sasrec",
        configs_dir / "sasrec.yaml",
        data_dir,
        checkpoint_dir,
        experiments_dir,
    )
    gru_rows, gru_ofat, gru_winner = _sweep_one_model(
        "gru4rec",
        configs_dir / "gru4rec.yaml",
        data_dir,
        checkpoint_dir,
        experiments_dir,
    )

    all_rows = sas_rows + gru_rows
    payload = {
        "protocol": "OFAT validation sweep (seed=42, val-only, test untouched)",
        "sasrec_ofat": sas_ofat,
        "gru4rec_ofat": gru_ofat,
        "sasrec_winner": sas_winner,
        "gru4rec_winner": gru_winner,
        "runs": all_rows,
    }
    _write_csv(experiments_dir / "hyperparameter_sweep.csv", _SWEEP_CSV_FIELDS, all_rows)
    _write_json(experiments_dir / "hyperparameter_sweep.json", payload)
    print(
        f"[Sweep Done] SASRec winner={sas_winner['run_id']} "
        f"(L={sas_winner['max_seq_len']}, D={sas_winner['embedding_dim']}, "
        f"drop={sas_winner['dropout']}, val_NDCG@10={sas_winner['val_ndcg10']:.4f}) | "
        f"GRU4Rec winner={gru_winner['run_id']} "
        f"(L={gru_winner['max_seq_len']}, D={gru_winner['embedding_dim']}, "
        f"drop={gru_winner['dropout']}, val_NDCG@10={gru_winner['val_ndcg10']:.4f})",
        flush=True,
    )
    return payload


def _configs_match(model_name: str, cfg_a: dict[str, Any], cfg_b: dict[str, Any]) -> bool:
    """Compare relevant model and training hyperparameters for seed=42 reuse."""
    keys = [
        "max_seq_len",
        "embedding_dim",
        "hidden_dim",
        "num_layers",
        "dropout",
        "batch_size",
        "learning_rate",
        "max_epochs",
        "patience",
        "seed",
    ]
    if model_name == "sasrec":
        keys.append("num_heads")
    for key in keys:
        if cfg_a.get(key) != cfg_b.get(key):
            return False
    return True


def _try_reuse_seed42(
    model_name: str,
    final_cfg: dict[str, Any],
    target_run_id: str,
    checkpoint_dir: Path,
    experiments_dir: Path,
) -> dict[str, Any] | None:
    """Reuse an identical existing seed=42 run to avoid duplicate GPU training."""
    target_summary_path = experiments_dir / f"{target_run_id}_summary.json"
    target_ckpt_path = checkpoint_dir / f"{target_run_id}.pt"
    target_hist_path = experiments_dir / f"{target_run_id}_history.csv"
    if target_summary_path.is_file() and target_ckpt_path.is_file():
        return _load_summary(target_summary_path)

    for summary_path in sorted(experiments_dir.glob(f"{model_name}*_summary.json")):
        if "_final_" in summary_path.name:
            continue
        candidate = _load_summary(summary_path)
        if int(candidate.get("seed", -1)) != 42:
            continue
        if not _configs_match(model_name, candidate.get("config", {}), final_cfg):
            continue

        raw_ckpt = Path(candidate["checkpoint_path"])
        raw_hist = Path(candidate["history_path"])
        src_ckpt = raw_ckpt if raw_ckpt.is_absolute() else (REPO_ROOT / raw_ckpt)
        src_hist = raw_hist if raw_hist.is_absolute() else (REPO_ROOT / raw_hist)
        if not (src_ckpt.is_file() and src_hist.is_file()):
            continue

        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        experiments_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_ckpt, target_ckpt_path)
        shutil.copy2(src_hist, target_hist_path)

        reused_summary = dict(candidate)
        reused_summary["run_id"] = target_run_id
        reused_summary["reused_from"] = candidate["run_id"]
        reused_summary["checkpoint_path"] = _to_repo_relative_posix(target_ckpt_path)
        reused_summary["history_path"] = _to_repo_relative_posix(target_hist_path)
        _write_json(target_summary_path, reused_summary)
        print(f"[Reuse] {target_run_id} reused identical seed=42 run {candidate['run_id']}", flush=True)
        return reused_summary

    return None


def _build_neural_model_from_ckpt(model_name: str, ckpt: dict[str, Any]) -> torch.nn.Module:
    """Construct GRU4Rec or SASRec from loaded checkpoint dict."""
    cfg = ckpt["config"]
    num_items = int(ckpt["num_items"])
    pad_id = int(ckpt.get("pad_id", 0))
    common = {
        "num_items": num_items,
        "max_seq_len": int(cfg["max_seq_len"]),
        "embedding_dim": int(cfg["embedding_dim"]),
        "hidden_dim": int(cfg["hidden_dim"]),
        "num_layers": int(cfg["num_layers"]),
        "dropout": float(cfg["dropout"]),
        "pad_id": pad_id,
    }
    if model_name == "gru4rec":
        model = GRU4Rec(**common)
    elif model_name == "sasrec":
        model = SASRec(**common, num_heads=int(cfg["num_heads"]))
    else:
        raise ValueError(f"Unsupported model_name: {model_name!r}")
    model.load_state_dict(ckpt["model_state_dict"])
    return model


def run_final_stage(
    configs_dir: Path,
    data_dir: Path,
    checkpoint_dir: Path,
    experiments_dir: Path,
) -> dict[str, Any]:
    """Run final multi-seed training (val-only) and a single held-out test comparison."""
    # Refresh Popularity artifact & summary with clean repo-relative POSIX paths.
    subprocess.run(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--model",
            "popularity",
            "--data-dir",
            str(data_dir),
            "--checkpoint-dir",
            str(checkpoint_dir),
            "--experiments-dir",
            str(experiments_dir),
        ],
        check=True,
        cwd=REPO_ROOT,
    )

    final_summaries: dict[str, list[dict[str, Any]]] = {"gru4rec": [], "sasrec": []}
    best_checkpoints: dict[str, Path] = {}

    for model_name in ("gru4rec", "sasrec"):
        cfg_path = configs_dir / f"{model_name}.yaml"
        with cfg_path.open("r", encoding="utf-8") as f:
            final_cfg = yaml.safe_load(f)

        for seed in _SEEDS:
            run_id = f"{model_name}_final_seed{seed}"
            summary = None
            if seed == 42:
                summary = _try_reuse_seed42(
                    model_name,
                    {**final_cfg, "seed": 42},
                    run_id,
                    checkpoint_dir,
                    experiments_dir,
                )
            if summary is None:
                summary = _run_train_cli(
                    model_name=model_name,
                    config_path=cfg_path,
                    seed=seed,
                    run_id=run_id,
                    data_dir=data_dir,
                    checkpoint_dir=checkpoint_dir,
                    experiments_dir=experiments_dir,
                )
            final_summaries[model_name].append(summary)

        best_run = max(
            final_summaries[model_name],
            key=lambda s: (float(s["best_val_ndcg10"]), float(s["best_val_hr10"])),
        )
        best_src = checkpoint_dir / f"{best_run['run_id']}.pt"
        best_dst = checkpoint_dir / f"{model_name}_best.pt"
        shutil.copy2(best_src, best_dst)
        best_checkpoints[model_name] = best_dst
        print(
            f"[Canonical Best] {model_name} -> {best_dst.name} "
            f"(from {best_run['run_id']}, val_NDCG@10={best_run['best_val_ndcg10']:.4f})",
            flush=True,
        )

    # Single fair held-out test evaluation & CPU latency benchmark across all models/seeds.
    with (data_dir / "splits.json").open("r", encoding="utf-8") as f:
        splits = json.load(f)
    with (data_dir / "item_mapping.json").open("r", encoding="utf-8") as f:
        item_mapping = json.load(f)

    num_items = int(item_mapping["num_items"])
    pad_id = int(item_mapping.get("pad_id", 0))

    per_run_records: list[dict[str, Any]] = []

    pop_model = PopularityRecommender.load(checkpoint_dir / "popularity.json")
    pop_val = evaluate_model(pop_model, splits, num_items, "val", max_seq_len=100, device="cpu", pad_id=pad_id)
    pop_test = evaluate_model(pop_model, splits, num_items, "test", max_seq_len=100, device="cpu", pad_id=pad_id)
    per_run_records.append(
        {
            "model": "popularity",
            "seed": 0,
            "run_id": "popularity",
            "best_epoch": 0,
            "checkpoint_path": _to_repo_relative_posix(checkpoint_dir / "popularity.json"),
            "val_hr10": float(pop_val["hr10"]),
            "val_ndcg10": float(pop_val["ndcg10"]),
            "test_hr10": float(pop_test["hr10"]),
            "test_ndcg10": float(pop_test["ndcg10"]),
            "cpu_ms_per_user": float(pop_test["inference_ms_per_user"]),
            "eligible_test_users": int(pop_test["eligible_users"]),
            "excluded_test_unseen": int(pop_test["excluded_unseen_users"]),
            "test_coverage_pct": float(pop_test["coverage_pct"]),
        }
    )

    for model_name in ("gru4rec", "sasrec"):
        for summary in final_summaries[model_name]:
            run_id = summary["run_id"]
            ckpt_path = checkpoint_dir / f"{run_id}.pt"
            ckpt = load_checkpoint(ckpt_path, map_location="cpu")
            model = _build_neural_model_from_ckpt(model_name, ckpt)
            cfg = ckpt["config"]
            max_seq_len = int(cfg["max_seq_len"])
            eval_bs = int(cfg.get("eval_batch_size", 256))

            val_m = evaluate_model(
                model, splits, num_items, "val", max_seq_len=max_seq_len, device="cpu", batch_size=eval_bs, pad_id=pad_id
            )
            test_m = evaluate_model(
                model, splits, num_items, "test", max_seq_len=max_seq_len, device="cpu", batch_size=eval_bs, pad_id=pad_id
            )
            per_run_records.append(
                {
                    "model": model_name,
                    "seed": int(ckpt["seed"]),
                    "run_id": run_id,
                    "best_epoch": int(ckpt["best_epoch"]),
                    "checkpoint_path": _to_repo_relative_posix(ckpt_path),
                    "val_hr10": float(val_m["hr10"]),
                    "val_ndcg10": float(val_m["ndcg10"]),
                    "test_hr10": float(test_m["hr10"]),
                    "test_ndcg10": float(test_m["ndcg10"]),
                    "cpu_ms_per_user": float(test_m["inference_ms_per_user"]),
                    "eligible_test_users": int(test_m["eligible_users"]),
                    "excluded_test_unseen": int(test_m["excluded_unseen_users"]),
                    "test_coverage_pct": float(test_m["coverage_pct"]),
                }
            )

    summary_by_model: dict[str, dict[str, Any]] = {}
    csv_rows: list[dict[str, Any]] = []
    for rec in per_run_records:
        csv_rows.append(
            {
                "row_type": "seed_run",
                "model": rec["model"],
                "seed": rec["seed"],
                "run_id": rec["run_id"],
                "best_epoch": rec["best_epoch"],
                "val_hr10": rec["val_hr10"],
                "val_hr10_std": 0.0,
                "val_ndcg10": rec["val_ndcg10"],
                "val_ndcg10_std": 0.0,
                "test_hr10": rec["test_hr10"],
                "test_hr10_std": 0.0,
                "test_ndcg10": rec["test_ndcg10"],
                "test_ndcg10_std": 0.0,
                "cpu_ms_per_user": rec["cpu_ms_per_user"],
                "eligible_test_users": rec["eligible_test_users"],
                "excluded_test_unseen": rec["excluded_test_unseen"],
                "test_coverage_pct": rec["test_coverage_pct"],
            }
        )

    for model_name in ("popularity", "gru4rec", "sasrec"):
        m_recs = [r for r in per_run_records if r["model"] == model_name]
        ddof = 1 if len(m_recs) > 1 else 0
        val_hr_m, val_hr_s = float(np.mean([r["val_hr10"] for r in m_recs])), float(np.std([r["val_hr10"] for r in m_recs], ddof=ddof))
        val_nd_m, val_nd_s = float(np.mean([r["val_ndcg10"] for r in m_recs])), float(np.std([r["val_ndcg10"] for r in m_recs], ddof=ddof))
        tst_hr_m, tst_hr_s = float(np.mean([r["test_hr10"] for r in m_recs])), float(np.std([r["test_hr10"] for r in m_recs], ddof=ddof))
        tst_nd_m, tst_nd_s = float(np.mean([r["test_ndcg10"] for r in m_recs])), float(np.std([r["test_ndcg10"] for r in m_recs], ddof=ddof))
        lat_m, lat_s = float(np.mean([r["cpu_ms_per_user"] for r in m_recs])), float(np.std([r["cpu_ms_per_user"] for r in m_recs], ddof=ddof))
        best_rec = max(m_recs, key=lambda r: (r["val_ndcg10"], r["val_hr10"]))

        summary_by_model[model_name] = {
            "num_seeds": len(m_recs),
            "seeds": [r["seed"] for r in m_recs],
            "val_hr10_mean": val_hr_m,
            "val_hr10_std": val_hr_s,
            "val_ndcg10_mean": val_nd_m,
            "val_ndcg10_std": val_nd_s,
            "test_hr10_mean": tst_hr_m,
            "test_hr10_std": tst_hr_s,
            "test_ndcg10_mean": tst_nd_m,
            "test_ndcg10_std": tst_nd_s,
            "cpu_ms_per_user_mean": lat_m,
            "cpu_ms_per_user_std": lat_s,
            "best_seed": best_rec["seed"],
            "best_checkpoint": (
                _to_repo_relative_posix(checkpoint_dir / "popularity.json")
                if model_name == "popularity"
                else _to_repo_relative_posix(best_checkpoints[model_name])
            ),
            "eligible_test_users": m_recs[0]["eligible_test_users"],
            "excluded_test_unseen": m_recs[0]["excluded_test_unseen"],
            "test_coverage_pct": m_recs[0]["test_coverage_pct"],
        }
        csv_rows.append(
            {
                "row_type": "summary_mean_std",
                "model": model_name,
                "seed": "mean±std",
                "run_id": f"{model_name}_summary",
                "best_epoch": best_rec["best_epoch"],
                "val_hr10": val_hr_m,
                "val_hr10_std": val_hr_s,
                "val_ndcg10": val_nd_m,
                "val_ndcg10_std": val_nd_s,
                "test_hr10": tst_hr_m,
                "test_hr10_std": tst_hr_s,
                "test_ndcg10": tst_nd_m,
                "test_ndcg10_std": tst_nd_s,
                "cpu_ms_per_user": lat_m,
                "eligible_test_users": m_recs[0]["eligible_test_users"],
                "excluded_test_unseen": m_recs[0]["excluded_test_unseen"],
                "test_coverage_pct": m_recs[0]["test_coverage_pct"],
            }
        )

    comparison_payload = {
        "eval_device": "cpu",
        "std_ddof": 1,
        "eligible_test_users": per_run_records[0]["eligible_test_users"],
        "excluded_test_unseen": per_run_records[0]["excluded_test_unseen"],
        "test_coverage_pct": per_run_records[0]["test_coverage_pct"],
        "per_run": per_run_records,
        "summary": summary_by_model,
    }
    _write_csv(experiments_dir / "model_comparison.csv", _COMPARISON_CSV_FIELDS, csv_rows)
    _write_json(experiments_dir / "model_comparison.json", comparison_payload)
    print("[Final Comparison Saved] experiments/model_comparison.{csv,json}", flush=True)
    return comparison_payload


def run_analyze_stage(
    data_dir: Path,
    checkpoint_dir: Path,
    experiments_dir: Path,
) -> dict[str, Any]:
    """Run held-out test error analysis across canonical best checkpoints."""
    with (data_dir / "splits.json").open("r", encoding="utf-8") as f:
        splits = json.load(f)
    with (data_dir / "item_mapping.json").open("r", encoding="utf-8") as f:
        item_mapping = json.load(f)
    movies_df = pd.read_csv(data_dir / "movies.csv")

    num_items = int(item_mapping["num_items"])
    pad_id = int(item_mapping.get("pad_id", 0))

    sas_ckpt = load_checkpoint(checkpoint_dir / "sasrec_best.pt", map_location="cpu")
    gru_ckpt = load_checkpoint(checkpoint_dir / "gru4rec_best.pt", map_location="cpu")
    pop_model = PopularityRecommender.load(checkpoint_dir / "popularity.json")

    sas_model = _build_neural_model_from_ckpt("sasrec", sas_ckpt)
    gru_model = _build_neural_model_from_ckpt("gru4rec", gru_ckpt)

    analysis = analyze_errors(
        sasrec_model=sas_model,
        gru4rec_model=gru_model,
        popularity_model=pop_model,
        splits=splits,
        movies_df=movies_df,
        num_items=num_items,
        sasrec_max_seq_len=int(sas_ckpt["config"]["max_seq_len"]),
        gru4rec_max_seq_len=int(gru_ckpt["config"]["max_seq_len"]),
        pad_fn=pad_sequence,
        rank_fn=compute_ranking_metrics,
        device="cpu",
        top_k=10,
        batch_size=256,
        pad_id=pad_id,
        num_case_studies=5,
    )
    _write_json(experiments_dir / "error_analysis.json", analysis)
    print("[Error Analysis Saved] experiments/error_analysis.json", flush=True)
    return analysis


def run_plots_stage(experiments_dir: Path, figures_dir: Path) -> list[str]:
    """Generate all 4 Phase 5 PNG figures."""
    paths = plot_results(experiments_dir=experiments_dir, figures_dir=figures_dir)
    print(f"[Plots Saved] {paths}", flush=True)
    return paths


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for Phase 5 experiments."""
    parser = argparse.ArgumentParser(description="Run Phase 5 CineNext AI experiments.")
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["sweep", "final", "analyze", "plots", "all"],
        help="Experiment stage to run.",
    )
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "processed")
    parser.add_argument("--configs-dir", type=Path, default=REPO_ROOT / "configs")
    parser.add_argument("--checkpoint-dir", type=Path, default=REPO_ROOT / "checkpoints")
    parser.add_argument("--experiments-dir", type=Path, default=REPO_ROOT / "experiments")
    parser.add_argument("--figures-dir", type=Path, default=REPO_ROOT / "experiments" / "figures")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Execute requested Phase 5 experiment stage(s)."""
    args = build_parser().parse_args(argv)
    if args.stage in {"sweep", "all"}:
        run_sweep_stage(args.configs_dir, args.data_dir, args.checkpoint_dir, args.experiments_dir)
    if args.stage in {"final", "all"}:
        run_final_stage(args.configs_dir, args.data_dir, args.checkpoint_dir, args.experiments_dir)
    if args.stage in {"analyze", "all"}:
        run_analyze_stage(args.data_dir, args.checkpoint_dir, args.experiments_dir)
    if args.stage in {"plots", "all"}:
        run_plots_stage(args.experiments_dir, args.figures_dir)


if __name__ == "__main__":
    main()
