# Project: CineNext AI — Team 39
# File: src/models/popularity.py
# Responsible Student: Quách Tú Mỹ
# Purpose: Training-frequency Popularity baseline recommender (pure Python/NumPy)

import json
from pathlib import Path

import numpy as np


class PopularityRecommender:
    """Global non-personalized baseline ranking items by training frequency.

    Counts item occurrences strictly from training sequences, excludes PAD_ID,
    and breaks equal-count ties deterministically by ascending item_id.
    """

    def __init__(self) -> None:
        self.num_items: int = 0
        self.pad_id: int = 0
        self.item_counts: np.ndarray | None = None

    def _require_fitted(self) -> np.ndarray:
        """Return fitted score array or raise if the model has not been fitted/loaded."""
        if self.item_counts is None or self.num_items < 1:
            raise RuntimeError(
                "PopularityRecommender must be fitted or loaded before inference or saving."
            )
        return self.item_counts

    def fit(
        self,
        train_sequences: dict[str, list[int]] | dict[int, list[int]],
        num_items: int,
        pad_id: int = 0,
    ) -> "PopularityRecommender":
        """Count item frequencies strictly across training sequences."""
        if isinstance(num_items, bool) or int(num_items) < 1:
            raise ValueError(f"num_items must be >= 1, got {num_items}")
        if isinstance(pad_id, bool) or int(pad_id) != 0:
            raise ValueError(f"pad_id must be 0 per data contract, got {pad_id}")

        num_items_int = int(num_items)
        pad_id_int = int(pad_id)

        # Accumulate exact integer counts first, then convert to float32 for scoring.
        counts = np.zeros(num_items_int + 1, dtype=np.int64)
        for seq in train_sequences.values():
            for raw_item_id in seq:
                if isinstance(raw_item_id, bool):
                    raise ValueError(f"Invalid boolean item ID in sequence: {raw_item_id}")
                item_id = int(raw_item_id)
                if item_id == pad_id_int:
                    continue
                if item_id < 1 or item_id > num_items_int:
                    raise ValueError(
                        f"Item ID {item_id} out of valid range [1, {num_items_int}]"
                    )
                counts[item_id] += 1

        float_counts = counts.astype(np.float32)
        float_counts[pad_id_int] = -np.inf

        self.num_items = num_items_int
        self.pad_id = pad_id_int
        self.item_counts = float_counts
        return self

    def predict_scores(self) -> np.ndarray:
        """Return a fresh copy of scores with shape (num_items + 1,) and pad_id=-inf."""
        item_counts = self._require_fitted()
        scores = item_counts.copy()
        scores[self.pad_id] = -np.inf
        return scores

    def recommend(
        self,
        history: list[int],
        top_k: int = 10,
        exclude_seen: bool = True,
    ) -> list[tuple[int, float]]:
        """Rank unseen catalog items by descending training count and ascending item_id."""
        self._require_fitted()
        if isinstance(top_k, bool) or int(top_k) < 0:
            raise ValueError(f"top_k must be >= 0, got {top_k}")
        top_k_int = int(top_k)
        if top_k_int == 0:
            return []

        scores = self.predict_scores()
        if exclude_seen:
            for raw_item_id in history:
                if isinstance(raw_item_id, bool):
                    continue
                item_id = int(raw_item_id)
                if 1 <= item_id <= self.num_items:
                    scores[item_id] = -np.inf

        eligible_count = int(np.sum(np.isfinite(scores)))
        if eligible_count == 0:
            return []

        k = min(top_k_int, eligible_count)
        item_ids = np.arange(self.num_items + 1, dtype=np.int64)
        # Lexsort uses the last key as primary: -scores ascending (score desc), item_id ascending.
        ranked_ids = np.lexsort((item_ids, -scores))
        return [(int(item_id), float(scores[item_id])) for item_id in ranked_ids[:k]]

    def save(self, path: str | Path) -> Path:
        """Serialize popularity counts to JSON matching the shared checkpoint contract."""
        item_counts = self._require_fitted()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "model_name": "popularity",
            "num_items": int(self.num_items),
            "pad_id": int(self.pad_id),
            "item_counts": {
                str(item_id): int(item_counts[item_id])
                for item_id in range(1, self.num_items + 1)
            },
        }
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "PopularityRecommender":
        """Load a serialized PopularityRecommender JSON artifact."""
        in_path = Path(path)
        with in_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        if not isinstance(payload, dict) or payload.get("model_name") != "popularity":
            raise ValueError(f"Invalid popularity checkpoint format in {in_path}")

        num_items = payload.get("num_items")
        pad_id = payload.get("pad_id", 0)
        raw_counts = payload.get("item_counts")

        if isinstance(num_items, bool) or not isinstance(num_items, int) or num_items < 1:
            raise ValueError(f"Invalid num_items in popularity checkpoint: {num_items}")
        if isinstance(pad_id, bool) or not isinstance(pad_id, int) or pad_id != 0:
            raise ValueError(f"Invalid pad_id in popularity checkpoint: {pad_id}")
        if not isinstance(raw_counts, dict):
            raise ValueError("Invalid item_counts mapping in popularity checkpoint")

        counts = np.zeros(num_items + 1, dtype=np.float32)
        for raw_key, raw_val in raw_counts.items():
            item_id = int(raw_key)
            if item_id < 1 or item_id > num_items:
                raise ValueError(f"Out-of-range item_id {item_id} in popularity checkpoint")
            if isinstance(raw_val, bool) or int(raw_val) < 0:
                raise ValueError(f"Invalid count {raw_val} for item_id {item_id}")
            counts[item_id] = float(int(raw_val))

        counts[pad_id] = -np.inf

        instance = cls()
        instance.num_items = int(num_items)
        instance.pad_id = int(pad_id)
        instance.item_counts = counts
        return instance
