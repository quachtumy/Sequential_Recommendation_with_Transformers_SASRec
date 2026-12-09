# Project: CineNext AI — Team 39
# File: src/evaluation/analyze_errors.py
# Responsible Student: Quách Tú Mỹ
# Purpose: Held-out test error analysis across history length, popularity tiers, genre shift, and case studies

from collections import Counter
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import torch


def _sort_user_key(user_id: str | int) -> tuple[int, int, str]:
    """Order numeric user IDs ascending before string user IDs."""
    if isinstance(user_id, int) and not isinstance(user_id, bool):
        return (0, user_id, "")
    if isinstance(user_id, str) and user_id.isdigit():
        return (0, int(user_id), user_id)
    return (1, 0, str(user_id))


def _parse_genres(genres_str: Any) -> set[str]:
    """Split pipe-delimited genre string into normalized non-empty labels."""
    if genres_str is None or (isinstance(genres_str, float) and np.isnan(genres_str)):
        return set()
    raw = str(genres_str).strip()
    if not raw or raw.lower() == "(no genres listed)":
        return set()
    return {part.strip() for part in raw.split("|") if part.strip()}


def _build_movie_lookup(movies_df: pd.DataFrame) -> dict[int, dict[str, Any]]:
    """Build item_id -> {title, genres, genre_set} lookup from movies.csv DataFrame."""
    lookup: dict[int, dict[str, Any]] = {}
    if movies_df.empty:
        return lookup
    for row in movies_df.itertuples(index=False):
        item_id = int(row.item_id)
        title = str(row.title)
        genres = str(row.genres)
        lookup[item_id] = {
            "title": title,
            "genres": genres,
            "genre_set": _parse_genres(genres),
        }
    return lookup


def _compute_popularity_tiers(
    splits: dict[str, dict],
    num_items: int,
) -> tuple[dict[int, str], Counter[int], dict[str, Any]]:
    """Assign each item 1..num_items to head (top 10%), mid (next 30%), or tail (bottom 60%)."""
    train_counts: Counter[int] = Counter()
    for entry in splits.values():
        train_counts.update(int(item_id) for item_id in entry["train"])

    sorted_items = sorted(
        range(1, num_items + 1),
        key=lambda iid: (-train_counts[iid], iid),
    )
    head_end = max(1, int(round(0.10 * num_items)))
    mid_end = max(head_end, int(round(0.40 * num_items)))

    item_tier: dict[int, str] = {}
    for idx, item_id in enumerate(sorted_items):
        if idx < head_end:
            item_tier[item_id] = "head"
        elif idx < mid_end:
            item_tier[item_id] = "mid"
        else:
            item_tier[item_id] = "tail"

    head_min = int(train_counts[sorted_items[head_end - 1]])
    mid_min = int(train_counts[sorted_items[mid_end - 1]]) if mid_end > head_end else head_min
    tier_stats = {
        "head_items": head_end,
        "mid_items": mid_end - head_end,
        "tail_items": num_items - mid_end,
        "head_min_train_count": head_min,
        "mid_min_train_count": mid_min,
    }
    return item_tier, train_counts, tier_stats


def _score_neural_cases(
    model: Any,
    cases: list[dict[str, Any]],
    num_items: int,
    max_seq_len: int,
    pad_fn: Callable[[list[int], int, int], list[int]],
    rank_fn: Callable[[np.ndarray, int, int], tuple[float, float, int]],
    eval_device: torch.device,
    top_k: int,
    batch_size: int,
    pad_id: int,
) -> list[tuple[float, float, int]]:
    """Evaluate a neural model on all eligible test cases and return (hr, ndcg, rank) tuples."""
    results: list[tuple[float, float, int]] = []
    model.eval()
    model.to(eval_device)

    with torch.no_grad():
        for start in range(0, len(cases), batch_size):
            batch = cases[start : start + batch_size]
            padded = [pad_fn(case["test_history"], max_seq_len, pad_id) for case in batch]
            input_ids = torch.tensor(padded, dtype=torch.long, device=eval_device)  # (B, L)
            logits = model.predict_all(input_ids).detach().cpu().numpy()  # (B, num_items + 1)

            if logits.shape[1] != num_items + 1:
                raise ValueError(
                    f"Expected catalog width {num_items + 1}, got {logits.shape[1]}"
                )

            for row_scores, case in zip(logits, batch):
                masked = np.array(row_scores, dtype=np.float64, copy=True)
                masked[case["mask_list"]] = -np.inf
                results.append(rank_fn(masked, case["target_id"], top_k))

    return results


def _get_neural_top3_titles(
    model: Any,
    case: dict[str, Any],
    max_seq_len: int,
    pad_fn: Callable[[list[int], int, int], list[int]],
    movie_lookup: dict[int, dict[str, Any]],
    eval_device: torch.device,
    pad_id: int,
) -> list[str]:
    """Compute top-3 unmasked predicted movie titles for a single case-study user."""
    model.eval()
    model.to(eval_device)
    with torch.no_grad():
        padded = pad_fn(case["test_history"], max_seq_len, pad_id)
        input_ids = torch.tensor([padded], dtype=torch.long, device=eval_device)  # (1, L)
        scores = model.predict_all(input_ids)[0].detach().cpu().numpy().astype(np.float64)

    scores[case["mask_list"]] = -np.inf
    item_ids = np.arange(scores.size, dtype=np.int64)
    ranked = np.lexsort((item_ids, -scores))
    top3_ids = [int(iid) for iid in ranked[:3] if iid != pad_id and np.isfinite(scores[iid])]
    return [movie_lookup.get(iid, {}).get("title", f"Item {iid}") for iid in top3_ids]


def _aggregate_group_metrics(
    indices: list[int],
    label: str,
    metrics_by_model: dict[str, list[tuple[float, float, int]]],
) -> dict[str, Any]:
    """Aggregate HR@10 and NDCG@10 across three models for a user subset."""
    count = len(indices)
    out: dict[str, Any] = {"label": label, "user_count": count}
    for model_name, metrics in metrics_by_model.items():
        if count == 0:
            out[model_name] = {"hr10": 0.0, "ndcg10": 0.0}
        else:
            hr_avg = float(sum(metrics[i][0] for i in indices) / count)
            ndcg_avg = float(sum(metrics[i][1] for i in indices) / count)
            out[model_name] = {"hr10": hr_avg, "ndcg10": ndcg_avg}
    return out


def analyze_errors(
    sasrec_model: Any,
    gru4rec_model: Any,
    popularity_model: Any,
    splits: dict[str, dict],
    movies_df: pd.DataFrame,
    num_items: int,
    sasrec_max_seq_len: int,
    gru4rec_max_seq_len: int,
    pad_fn: Callable[[list[int], int, int], list[int]],
    rank_fn: Callable[[np.ndarray, int, int], tuple[float, float, int]],
    device: str | torch.device = "cpu",
    top_k: int = 10,
    batch_size: int = 256,
    pad_id: int = 0,
    num_case_studies: int = 5,
) -> dict[str, Any]:
    """Run held-out test error analysis across history length, popularity tiers, genre shift, and case studies."""
    if num_items < 1:
        raise ValueError(f"num_items must be >= 1, got {num_items}")
    if sasrec_max_seq_len < 1 or gru4rec_max_seq_len < 1:
        raise ValueError("max_seq_len values must be >= 1")
    if top_k < 1 or batch_size < 1 or num_case_studies < 0:
        raise ValueError("top_k >= 1, batch_size >= 1, and num_case_studies >= 0 required")

    eval_device = torch.device(device)
    movie_lookup = _build_movie_lookup(movies_df)
    item_tier, train_counts, tier_stats = _compute_popularity_tiers(splits, num_items)

    cases: list[dict[str, Any]] = []
    excluded_unseen_users = 0
    total_users = len(splits)

    for uid in sorted(splits.keys(), key=_sort_user_key):
        entry = splits[uid]
        raw_target = entry["test"]
        if raw_target is None:
            excluded_unseen_users += 1
            continue

        target_id = int(raw_target)
        train_hist = [int(x) for x in entry["train"]]
        val_item = entry["val"]
        test_history = train_hist + ([int(val_item)] if val_item is not None else [])
        mask_items = {int(pad_id)} | set(test_history)

        if not (1 <= target_id <= num_items):
            raise ValueError(f"Test target {target_id} out of range [1, {num_items}]")
        if target_id in mask_items:
            raise ValueError(f"Leakage: test target {target_id} in masked history for user {uid}")

        train_len = len(train_hist)
        if train_len < 50:
            len_bin = "short"
        elif train_len < 150:
            len_bin = "medium"
        else:
            len_bin = "long"

        recent_5 = test_history[-5:]
        recent_genres: set[str] = set()
        for item_id in recent_5:
            recent_genres.update(movie_lookup.get(item_id, {}).get("genre_set", set()))
        target_genres = movie_lookup.get(target_id, {}).get("genre_set", set())
        genre_bin = "consistent_genre" if (recent_genres & target_genres) else "genre_shift"

        cases.append(
            {
                "user_id": str(uid),
                "train_len": train_len,
                "history_len": len(test_history),
                "test_history": test_history,
                "recent_5": recent_5,
                "target_id": target_id,
                "mask_list": sorted(mask_items),
                "len_bin": len_bin,
                "pop_tier": item_tier[target_id],
                "genre_bin": genre_bin,
            }
        )

    eligible_users = len(cases)
    coverage_pct = float(100.0 * eligible_users / total_users) if total_users > 0 else 0.0

    # Score all three models identically on held-out test cases.
    sasrec_metrics = _score_neural_cases(
        sasrec_model,
        cases,
        num_items,
        sasrec_max_seq_len,
        pad_fn,
        rank_fn,
        eval_device,
        top_k,
        batch_size,
        pad_id,
    )
    gru4rec_metrics = _score_neural_cases(
        gru4rec_model,
        cases,
        num_items,
        gru4rec_max_seq_len,
        pad_fn,
        rank_fn,
        eval_device,
        top_k,
        batch_size,
        pad_id,
    )
    pop_base = np.asarray(popularity_model.predict_scores(), dtype=np.float64)
    if pop_base.shape != (num_items + 1,):
        raise ValueError(
            f"Expected popularity scores shape ({num_items + 1},), got {pop_base.shape}"
        )
    pop_metrics: list[tuple[float, float, int]] = []
    for case in cases:
        masked = np.array(pop_base, dtype=np.float64, copy=True)
        masked[case["mask_list"]] = -np.inf
        pop_metrics.append(rank_fn(masked, case["target_id"], top_k))

    metrics_by_model = {
        "popularity": pop_metrics,
        "gru4rec": gru4rec_metrics,
        "sasrec": sasrec_metrics,
    }

    all_indices = list(range(eligible_users))
    overall_agg = _aggregate_group_metrics(all_indices, "Overall Test", metrics_by_model)
    overall = {
        "eligible_users": eligible_users,
        "excluded_unseen_users": excluded_unseen_users,
        "total_users": total_users,
        "coverage_pct": coverage_pct,
        "popularity": overall_agg["popularity"],
        "gru4rec": overall_agg["gru4rec"],
        "sasrec": overall_agg["sasrec"],
    }

    len_bins = [("short", "Short (<50)"), ("medium", "Medium (50-149)"), ("long", "Long (>=150)")]
    by_history_length = {
        key: _aggregate_group_metrics(
            [i for i, c in enumerate(cases) if c["len_bin"] == key],
            label,
            metrics_by_model,
        )
        for key, label in len_bins
    }

    pop_tiers = [
        ("head", "Head (Top 10%)"),
        ("mid", "Mid (Next 30%)"),
        ("tail", "Tail (Bottom 60%)"),
    ]
    by_target_popularity = {
        key: _aggregate_group_metrics(
            [i for i, c in enumerate(cases) if c["pop_tier"] == key],
            label,
            metrics_by_model,
        )
        for key, label in pop_tiers
    }

    genre_bins = [
        ("consistent_genre", "Consistent Genre"),
        ("genre_shift", "Genre Shift"),
    ]
    by_genre_shift = {
        key: _aggregate_group_metrics(
            [i for i, c in enumerate(cases) if c["genre_bin"] == key],
            label,
            metrics_by_model,
        )
        for key, label in genre_bins
    }

    both_hit = sum(
        1 for i in all_indices if sasrec_metrics[i][2] <= top_k and gru4rec_metrics[i][2] <= top_k
    )
    sas_only = sum(
        1 for i in all_indices if sasrec_metrics[i][2] <= top_k and gru4rec_metrics[i][2] > top_k
    )
    gru_only = sum(
        1 for i in all_indices if gru4rec_metrics[i][2] <= top_k and sasrec_metrics[i][2] > top_k
    )
    both_miss = eligible_users - both_hit - sas_only - gru_only

    def _outcome_entry(count: int) -> dict[str, int | float]:
        pct = float(100.0 * count / eligible_users) if eligible_users > 0 else 0.0
        return {"count": count, "pct": pct}

    sasrec_vs_gru4rec_outcomes = {
        "total_eligible": eligible_users,
        "both_hit": _outcome_entry(both_hit),
        "sasrec_only_hit": _outcome_entry(sas_only),
        "gru4rec_only_hit": _outcome_entry(gru_only),
        "both_miss": _outcome_entry(both_miss),
    }

    sas_win_indices = [
        i for i in all_indices if sasrec_metrics[i][2] <= top_k and gru4rec_metrics[i][2] > top_k
    ]
    sas_win_indices.sort(
        key=lambda i: (
            -(gru4rec_metrics[i][2] - sasrec_metrics[i][2]),
            _sort_user_key(cases[i]["user_id"]),
        )
    )

    gru_win_indices = [
        i for i in all_indices if gru4rec_metrics[i][2] <= top_k and sasrec_metrics[i][2] > top_k
    ]
    gru_win_indices.sort(
        key=lambda i: (
            -(sasrec_metrics[i][2] - gru4rec_metrics[i][2]),
            _sort_user_key(cases[i]["user_id"]),
        )
    )

    def _build_case_record(idx: int) -> dict[str, Any]:
        case = cases[idx]
        target_id = case["target_id"]
        target_meta = movie_lookup.get(target_id, {"title": f"Item {target_id}", "genres": ""})
        return {
            "user_id": case["user_id"],
            "history_len": case["history_len"],
            "recent_5_movies": [
                {
                    "item_id": iid,
                    "title": movie_lookup.get(iid, {}).get("title", f"Item {iid}"),
                    "genres": movie_lookup.get(iid, {}).get("genres", ""),
                }
                for iid in case["recent_5"]
            ],
            "target_movie": {
                "item_id": target_id,
                "title": target_meta["title"],
                "genres": target_meta["genres"],
                "train_count": int(train_counts[target_id]),
            },
            "sasrec_rank": int(sasrec_metrics[idx][2]),
            "gru4rec_rank": int(gru4rec_metrics[idx][2]),
            "popularity_rank": int(pop_metrics[idx][2]),
            "sasrec_top3": _get_neural_top3_titles(
                sasrec_model,
                case,
                sasrec_max_seq_len,
                pad_fn,
                movie_lookup,
                eval_device,
                pad_id,
            ),
            "gru4rec_top3": _get_neural_top3_titles(
                gru4rec_model,
                case,
                gru4rec_max_seq_len,
                pad_fn,
                movie_lookup,
                eval_device,
                pad_id,
            ),
        }

    case_studies = {
        "sasrec_wins_gru4rec_fails": [
            _build_case_record(idx) for idx in sas_win_indices[:num_case_studies]
        ],
        "gru4rec_wins_sasrec_fails": [
            _build_case_record(idx) for idx in gru_win_indices[:num_case_studies]
        ],
    }

    return {
        "overall": overall,
        "popularity_tier_stats": tier_stats,
        "by_history_length": by_history_length,
        "by_target_popularity": by_target_popularity,
        "by_genre_shift": by_genre_shift,
        "sasrec_vs_gru4rec_outcomes": sasrec_vs_gru4rec_outcomes,
        "case_studies": case_studies,
    }
