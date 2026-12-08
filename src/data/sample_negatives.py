# Project: CineNext AI — Team 39
# File: src/data/sample_negatives.py
# Owner: @data
# Responsible Student: Quách Tú Mỹ
# Purpose: Uniform vectorized negative item sampling excluding padding and forbidden items

import numpy as np


def sample_negatives(
    num_items: int,
    forbidden_items: set[int] | frozenset[int],
    count: int,
    rng: np.random.Generator | None = None,
) -> list[int]:
    """Sample `count` negative item IDs uniformly from [1, num_items] \\ forbidden_items."""
    if num_items < 1:
        raise ValueError(f"num_items must be >= 1, got {num_items}")
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    if count == 0:
        return []

    valid_forbidden = {
        int(item_id) for item_id in forbidden_items if 1 <= int(item_id) <= num_items
    }
    eligible_count = num_items - len(valid_forbidden)
    if eligible_count <= 0:
        raise ValueError("No eligible items exist outside forbidden_items for negative sampling.")

    if rng is None:
        rng = np.random.default_rng()

    if not valid_forbidden:
        return [int(x) for x in rng.integers(1, num_items + 1, size=count, dtype=np.int64)]

    # Use direct uniform choice over eligible IDs when acceptance rate is low.
    if num_items <= 1_000_000 and eligible_count * 4 < num_items:
        mask = np.ones(num_items + 1, dtype=bool)
        mask[0] = False
        forbidden_arr = np.fromiter(valid_forbidden, dtype=np.int64, count=len(valid_forbidden))
        mask[forbidden_arr] = False
        eligible_items = np.flatnonzero(mask)
        sampled = rng.choice(eligible_items, size=count, replace=True)
        return [int(x) for x in sampled]

    forbidden_arr = np.fromiter(valid_forbidden, dtype=np.int64, count=len(valid_forbidden))
    acceptance_rate = eligible_count / num_items
    collected: list[np.ndarray] = []
    remaining = count

    while remaining > 0:
        # Oversample slightly according to expected rejection rate so 1-2 draws suffice.
        batch_size = min(max(int(np.ceil(remaining / acceptance_rate * 1.25)) + 8, 16), 200_000)
        candidates = rng.integers(1, num_items + 1, size=batch_size, dtype=np.int64)
        accepted = candidates[~np.isin(candidates, forbidden_arr)]
        if accepted.size > 0:
            take = min(remaining, int(accepted.size))
            collected.append(accepted[:take])
            remaining -= take

    result = np.concatenate(collected)
    return [int(x) for x in result]
