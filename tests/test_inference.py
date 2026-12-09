# Project: CineNext AI — Team 39
# File: tests/test_inference.py
# Responsible Student: Hoàng Ngọc So
# Purpose: Unit and integration tests for CPU inference engine and edge cases

from pathlib import Path

import pytest

from src.inference.recommend_movies import load_inference_artifacts, recommend_movies

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def cpu_artifacts() -> dict:
    """Load canonical Phase 5 checkpoints and processed MovieLens metadata on CPU."""
    return load_inference_artifacts(
        data_dir=REPO_ROOT / "data" / "processed",
        checkpoint_dir=REPO_ROOT / "checkpoints",
        device="cpu",
    )


def test_load_inference_artifacts_cpu_and_metadata(cpu_artifacts: dict) -> None:
    """Canonical checkpoints load onto CPU in eval mode with complete movie metadata."""
    assert cpu_artifacts["num_items"] == 3704
    assert cpu_artifacts["pad_id"] == 0
    assert cpu_artifacts["device"] == "cpu"
    assert len(cpu_artifacts["movie_lookup"]) == 3704
    assert len(cpu_artifacts["movies_catalog"]) == 3704
    assert len(cpu_artifacts["sample_users"]) == 6040

    for model_key in ("sasrec", "gru4rec"):
        model = cpu_artifacts["models"][model_key]
        assert not model.training
        assert model.item_emb.weight.device.type == "cpu"
        assert cpu_artifacts["max_seq_lens"][model_key] == 200


@pytest.mark.parametrize("model_name", ["sasrec", "gru4rec", "popularity"])
def test_recommend_movies_top10_contract_and_determinism(
    cpu_artifacts: dict, model_name: str
) -> None:
    """All three models return deterministic Top-10 recommendations excluding seen & PAD_ID."""
    history = [254, 1107, 1121, 2374]
    first = recommend_movies(history, model_name=model_name, artifacts=cpu_artifacts, top_k=10)
    second = recommend_movies(history, model_name=model_name, artifacts=cpu_artifacts, top_k=10)

    assert first["model_used"] == model_name
    assert first["requested_model"] == model_name
    assert first["fallback_used"] is False
    assert first["fallback_reason"] is None
    assert first["ignored_ids"] == []
    assert first["valid_history_count"] == 4
    assert first["truncated_to"] == 4
    assert first["latency_ms"] >= 0.0

    recs = first["recommendations"]
    assert len(recs) == 10
    assert [r["rank"] for r in recs] == list(range(1, 11))
    seen_set = set(history)
    for rec in recs:
        assert rec["item_id"] != 0
        assert 1 <= rec["item_id"] <= 3704
        assert rec["item_id"] not in seen_set
        assert isinstance(rec["raw_movie_id"], int)
        assert isinstance(rec["title"], str) and rec["title"]
        assert isinstance(rec["genres"], str)
        assert isinstance(rec["score"], float)

    scores = [r["score"] for r in recs]
    assert scores == sorted(scores, reverse=True)
    assert [r["item_id"] for r in recs] == [r["item_id"] for r in second["recommendations"]]
    assert scores == [r["score"] for r in second["recommendations"]]


def test_empty_history_triggers_popularity_fallback(cpu_artifacts: dict) -> None:
    """Empty history falls back transparently to Popularity for neural models."""
    pop_direct = recommend_movies([], model_name="popularity", artifacts=cpu_artifacts, top_k=10)
    assert pop_direct["model_used"] == "popularity"
    assert pop_direct["fallback_used"] is False
    assert pop_direct["fallback_reason"] is None

    for neural_model in ("sasrec", "gru4rec"):
        res = recommend_movies([], model_name=neural_model, artifacts=cpu_artifacts, top_k=10)
        assert res["requested_model"] == neural_model
        assert res["model_used"] == "popularity"
        assert res["fallback_used"] is True
        assert res["fallback_reason"] == (
            "Empty or unknown interaction history — showing Popularity fallback recommendations."
        )
        assert res["valid_history_count"] == 0
        assert res["truncated_to"] == 0
        assert [r["item_id"] for r in res["recommendations"]] == [
            r["item_id"] for r in pop_direct["recommendations"]
        ]


@pytest.mark.parametrize("history", [[2651], [254, 1107], [1, 2, 3]])
@pytest.mark.parametrize("model_name", ["sasrec", "gru4rec", "popularity"])
def test_short_histories_run_cleanly(
    cpu_artifacts: dict, model_name: str, history: list[int]
) -> None:
    """Short 1-3 item histories succeed cleanly without fallback or shape errors."""
    res = recommend_movies(history, model_name=model_name, artifacts=cpu_artifacts, top_k=10)
    assert res["model_used"] == model_name
    assert res["fallback_used"] is False
    assert res["valid_history_count"] == len(history)
    assert res["truncated_to"] == len(history)
    assert len(res["recommendations"]) == 10
    assert all(r["item_id"] not in set(history) for r in res["recommendations"])


def test_long_history_truncates_to_200_and_excludes_early_items(cpu_artifacts: dict) -> None:
    """Histories >200 truncate to 200 for neural scoring yet exclude all earlier seen items."""
    # Place top global movies early (positions 0..4, outside the recent 200-item window).
    early_popular = [2651, 254, 1107, 1121, 467]
    recent_tail = list(range(100, 345))  # 245 items
    long_history = early_popular + recent_tail  # 250 valid items total
    seen_all = set(long_history)

    for model_name in ("sasrec", "gru4rec"):
        res = recommend_movies(
            long_history, model_name=model_name, artifacts=cpu_artifacts, top_k=50
        )
        assert res["valid_history_count"] == 250
        assert res["truncated_to"] == 200
        assert len(res["recommendations"]) == 50
        rec_ids = {r["item_id"] for r in res["recommendations"]}
        assert not (rec_ids & seen_all)
        assert not (rec_ids & set(early_popular))


def test_unknown_and_invalid_ids_filtered_safely(cpu_artifacts: dict) -> None:
    """Zero, negative, out-of-range, bool, and non-int IDs are safely filtered to ignored_ids."""
    mixed = [0, -5, 99999, True, "bad", 254, 1107]
    res = recommend_movies(mixed, model_name="sasrec", artifacts=cpu_artifacts, top_k=10)
    assert res["model_used"] == "sasrec"
    assert res["fallback_used"] is False
    assert res["ignored_ids"] == [0, -5, 99999, True, "bad"]
    assert res["valid_history_count"] == 2
    assert len(res["recommendations"]) == 10

    all_invalid = [0, -1, 4000, False]
    fallback_res = recommend_movies(
        all_invalid, model_name="gru4rec", artifacts=cpu_artifacts, top_k=10
    )
    assert fallback_res["model_used"] == "popularity"
    assert fallback_res["fallback_used"] is True
    assert fallback_res["ignored_ids"] == [0, -1, 4000, False]
    assert fallback_res["valid_history_count"] == 0
    assert len(fallback_res["recommendations"]) == 10


def test_invalid_arguments_raise_value_error(cpu_artifacts: dict) -> None:
    """Unsupported model names or invalid top_k values fail fast with ValueError."""
    with pytest.raises(ValueError):
        recommend_movies([1, 2], model_name="bert4rec", artifacts=cpu_artifacts)
    with pytest.raises(ValueError):
        recommend_movies([1, 2], model_name="sasrec", artifacts=cpu_artifacts, top_k=0)
    with pytest.raises(ValueError):
        recommend_movies([1, 2], model_name="sasrec", artifacts=cpu_artifacts, top_k=True)
