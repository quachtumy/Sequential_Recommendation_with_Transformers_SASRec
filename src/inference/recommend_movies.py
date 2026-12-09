# Project: CineNext AI — Team 39
# File: src/inference/recommend_movies.py
# Responsible Student: Hoàng Ngọc So
# Purpose: CPU-ready inference engine loading canonical checkpoints with Popularity fallback

import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.data.pad_sequence import pad_sequence
from src.models.gru4rec import GRU4Rec
from src.models.popularity import PopularityRecommender
from src.models.sasrec import SASRec
from src.training.load_checkpoint import load_checkpoint

_SUPPORTED_MODELS = ("sasrec", "gru4rec", "popularity")
_FALLBACK_REASON = (
    "Empty or unknown interaction history — showing Popularity fallback recommendations."
)


def _sort_user_key(user_id: str) -> tuple[int, int, str]:
    """Order numeric user IDs ascending before non-numeric IDs."""
    if user_id.isdigit():
        return (0, int(user_id), user_id)
    return (1, 0, user_id)


def _build_neural_model(
    model_name: str,
    cfg: dict[str, Any],
    num_items: int,
    pad_id: int,
) -> GRU4Rec | SASRec:
    """Instantiate GRU4Rec or SASRec from a saved checkpoint configuration."""
    common_kwargs = {
        "num_items": num_items,
        "max_seq_len": int(cfg.get("max_seq_len", 200)),
        "embedding_dim": int(cfg.get("embedding_dim", 128)),
        "hidden_dim": int(cfg.get("hidden_dim", 128)),
        "num_layers": int(cfg.get("num_layers", 1 if model_name == "gru4rec" else 2)),
        "dropout": float(cfg.get("dropout", 0.2)),
        "pad_id": pad_id,
    }
    if model_name == "gru4rec":
        return GRU4Rec(**common_kwargs)
    if model_name == "sasrec":
        return SASRec(**common_kwargs, num_heads=int(cfg.get("num_heads", 2)))
    raise ValueError(f"Unsupported neural model: {model_name!r}")


def _load_single_neural_artifact(
    model_name: str,
    ckpt_path: Path,
    expected_num_items: int,
    expected_pad_id: int,
    target_device: torch.device,
) -> tuple[GRU4Rec | SASRec, int, dict[str, Any]]:
    """Load one neural checkpoint onto target_device in eval mode and validate schema."""
    ckpt = load_checkpoint(ckpt_path, map_location=target_device)
    if ckpt.get("model_name") != model_name:
        raise ValueError(
            f"Expected model_name={model_name!r} in {ckpt_path}, got {ckpt.get('model_name')!r}"
        )

    ckpt_num_items = int(ckpt["num_items"])
    ckpt_pad_id = int(ckpt.get("pad_id", expected_pad_id))
    if ckpt_num_items != expected_num_items or ckpt_pad_id != expected_pad_id:
        raise ValueError(
            f"Checkpoint {ckpt_path} vocabulary mismatch: "
            f"num_items={ckpt_num_items} (expected {expected_num_items}), "
            f"pad_id={ckpt_pad_id} (expected {expected_pad_id})"
        )

    cfg = dict(ckpt["config"])
    model = _build_neural_model(model_name, cfg, ckpt_num_items, ckpt_pad_id)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(target_device)
    model.eval()

    max_seq_len = int(cfg.get("max_seq_len", 200))
    meta = {
        "seed": int(ckpt["seed"]),
        "best_epoch": int(ckpt["best_epoch"]),
        "best_val_hr10": float(ckpt["best_val_hr10"]),
        "best_val_ndcg10": float(ckpt["best_val_ndcg10"]),
        "config": cfg,
        "checkpoint_path": str(ckpt_path),
    }
    return model, max_seq_len, meta


def load_inference_artifacts(
    data_dir: str | Path = "data/processed",
    checkpoint_dir: str | Path = "checkpoints",
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load processed MovieLens metadata, splits, and canonical models on CPU."""
    data_path = Path(data_dir)
    ckpt_path = Path(checkpoint_dir)
    target_device = torch.device(device)

    movies_df = pd.read_csv(data_path / "movies.csv")
    with (data_path / "item_mapping.json").open("r", encoding="utf-8") as f:
        item_mapping = json.load(f)
    with (data_path / "splits.json").open("r", encoding="utf-8") as f:
        splits = json.load(f)

    num_items = int(item_mapping["num_items"])
    pad_id = int(item_mapping.get("pad_id", 0))

    pop_path = ckpt_path / "popularity.json"
    popularity_model = PopularityRecommender.load(pop_path)
    if popularity_model.num_items != num_items or popularity_model.pad_id != pad_id:
        raise ValueError(
            f"Popularity checkpoint {pop_path} vocabulary mismatch: "
            f"num_items={popularity_model.num_items} (expected {num_items})"
        )

    gru_model, gru_max_len, gru_meta = _load_single_neural_artifact(
        model_name="gru4rec",
        ckpt_path=ckpt_path / "gru4rec_best.pt",
        expected_num_items=num_items,
        expected_pad_id=pad_id,
        target_device=target_device,
    )
    sas_model, sas_max_len, sas_meta = _load_single_neural_artifact(
        model_name="sasrec",
        ckpt_path=ckpt_path / "sasrec_best.pt",
        expected_num_items=num_items,
        expected_pad_id=pad_id,
        target_device=target_device,
    )

    pop_scores = popularity_model.predict_scores()
    movie_lookup: dict[int, dict[str, Any]] = {}
    catalog_rows: list[dict[str, Any]] = []
    for row in movies_df.itertuples(index=False):
        item_id = int(row.item_id)
        raw_movie_id = int(row.raw_movie_id)
        title = str(row.title)
        genres = str(row.genres)
        train_count = int(pop_scores[item_id]) if 1 <= item_id <= num_items else 0
        movie_lookup[item_id] = {
            "raw_movie_id": raw_movie_id,
            "title": title,
            "genres": genres,
        }
        catalog_rows.append(
            {
                "item_id": item_id,
                "raw_movie_id": raw_movie_id,
                "title": title,
                "genres": genres,
                "train_count": train_count,
            }
        )

    movies_catalog = pd.DataFrame(
        catalog_rows,
        columns=["item_id", "raw_movie_id", "title", "genres", "train_count"],
    )
    if not movies_catalog.empty:
        movies_catalog = movies_catalog.sort_values(
            by=["title", "item_id"], ascending=[True, True]
        ).reset_index(drop=True)

    user_ids = sorted((str(uid) for uid in splits.keys()), key=_sort_user_key)

    return {
        "num_items": num_items,
        "pad_id": pad_id,
        "device": str(target_device),
        "models": {
            "popularity": popularity_model,
            "gru4rec": gru_model,
            "sasrec": sas_model,
        },
        "max_seq_lens": {
            "popularity": None,
            "gru4rec": gru_max_len,
            "sasrec": sas_max_len,
        },
        "checkpoint_meta": {
            "popularity": {"checkpoint_path": str(pop_path)},
            "gru4rec": gru_meta,
            "sasrec": sas_meta,
        },
        "movie_lookup": movie_lookup,
        "movies_catalog": movies_catalog,
        "splits": splits,
        "sample_users": user_ids,
    }


def _partition_history_ids(
    history_item_ids: list[int],
    num_items: int,
    pad_id: int,
) -> tuple[list[int], list[Any]]:
    """Split input item IDs into valid catalog IDs [1..num_items] and ignored invalid IDs."""
    valid_history: list[int] = []
    ignored_ids: list[Any] = []
    for raw_id in history_item_ids:
        if isinstance(raw_id, bool):
            ignored_ids.append(raw_id)
            continue
        if isinstance(raw_id, (int, np.integer)):
            item_id = int(raw_id)
            if item_id != pad_id and 1 <= item_id <= num_items:
                valid_history.append(item_id)
            else:
                ignored_ids.append(item_id)
            continue
        ignored_ids.append(raw_id)
    return valid_history, ignored_ids


def recommend_movies(
    history_item_ids: list[int],
    model_name: str,
    artifacts: dict[str, Any],
    top_k: int = 10,
    exclude_seen: bool = True,
) -> dict[str, Any]:
    """Generate deterministic top-k movie recommendations on CPU with Popularity fallback."""
    if model_name not in _SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model_name {model_name!r}; expected one of {_SUPPORTED_MODELS}"
        )
    if isinstance(top_k, bool) or int(top_k) < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    top_k_int = int(top_k)

    num_items = int(artifacts["num_items"])
    pad_id = int(artifacts["pad_id"])
    movie_lookup: dict[int, dict[str, Any]] = artifacts["movie_lookup"]

    valid_history, ignored_ids = _partition_history_ids(
        history_item_ids=list(history_item_ids),
        num_items=num_items,
        pad_id=pad_id,
    )

    fallback_used = False
    fallback_reason: str | None = None
    model_used = model_name
    if not valid_history and model_name in {"sasrec", "gru4rec"}:
        model_used = "popularity"
        fallback_used = True
        fallback_reason = _FALLBACK_REASON

    t_start = time.perf_counter()

    if model_used == "popularity":
        pop_model: PopularityRecommender = artifacts["models"]["popularity"]
        scores = np.asarray(pop_model.predict_scores(), dtype=np.float64).copy()
        truncated_to = len(valid_history)
    else:
        neural_model: GRU4Rec | SASRec = artifacts["models"][model_used]
        max_seq_len = int(artifacts["max_seq_lens"][model_used])
        truncated_to = min(len(valid_history), max_seq_len)
        seq = pad_sequence(valid_history, max_seq_len, pad_id)
        model_device = neural_model.item_emb.weight.device
        input_ids = torch.tensor([seq], dtype=torch.long, device=model_device)  # (1, L)
        neural_model.eval()
        with torch.no_grad():
            logits = neural_model.predict_all(input_ids).squeeze(0)  # (num_items + 1,)
        scores = logits.detach().cpu().numpy().astype(np.float64, copy=True)

    if np.isnan(scores).any():
        raise RuntimeError(f"Model {model_used!r} produced NaN scores during inference.")

    # Always exclude PAD_ID=0, and exclude all valid items in the full history (including < -L).
    scores[pad_id] = -np.inf
    if exclude_seen and valid_history:
        scores[valid_history] = -np.inf

    eligible_count = int(np.sum(np.isfinite(scores)))
    if eligible_count == 0:
        ranked_ids = np.empty(0, dtype=np.int64)
    else:
        k = min(top_k_int, eligible_count)
        item_ids = np.arange(num_items + 1, dtype=np.int64)
        ranked_ids = np.lexsort((item_ids, -scores))[:k]

    recommendations: list[dict[str, Any]] = []
    for rank, raw_iid in enumerate(ranked_ids, start=1):
        item_id = int(raw_iid)
        if item_id == pad_id:
            continue
        meta = movie_lookup.get(
            item_id,
            {"raw_movie_id": None, "title": f"Movie #{item_id}", "genres": ""},
        )
        recommendations.append(
            {
                "rank": rank,
                "item_id": item_id,
                "raw_movie_id": meta["raw_movie_id"],
                "title": meta["title"],
                "genres": meta["genres"],
                "score": float(scores[item_id]),
            }
        )

    latency_ms = float((time.perf_counter() - t_start) * 1000.0)

    return {
        "model_used": model_used,
        "requested_model": model_name,
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
        "ignored_ids": ignored_ids,
        "valid_history_count": len(valid_history),
        "truncated_to": truncated_to,
        "latency_ms": latency_ms,
        "recommendations": recommendations,
    }
