# Project: CineNext AI — Team 39
# File: src/data/split_leave_one_out.py
# Owner: @data
# Responsible Student: Quách Tú Mỹ
# Purpose: Perform chronological leave-one-out split with training-only ID mappings

def split_leave_one_out(
    raw_sequences: dict[int, list[int]],
) -> tuple[dict[str, dict], dict, dict]:
    """Split user sequences via leave-one-out and build zero-leakage ID mappings.

    Item vocabulary (1..num_items, pad_id=0) is built strictly from training items.
    Validation or test targets unseen in training map to None rather than 0.
    """
    sorted_raw_users = sorted(int(uid) for uid in raw_sequences)

    raw_splits: list[tuple[int, list[int], int, int]] = []
    train_raw_items: set[int] = set()

    for raw_uid in sorted_raw_users:
        seq = raw_sequences[raw_uid]
        if len(seq) < 3:
            raise ValueError(
                f"User {raw_uid} has {len(seq)} interactions; >= 3 required for leave-one-out."
            )
        raw_train = [int(mid) for mid in seq[:-2]]
        raw_val = int(seq[-2])
        raw_test = int(seq[-1])
        raw_splits.append((raw_uid, raw_train, raw_val, raw_test))
        # Strict zero leakage: collect vocabulary solely from training interactions.
        train_raw_items.update(raw_train)

    sorted_train_items = sorted(train_raw_items)
    item_raw_to_id = {
        str(raw_mid): item_id for item_id, raw_mid in enumerate(sorted_train_items, start=1)
    }
    item_id_to_raw = {
        str(item_id): raw_mid for item_id, raw_mid in enumerate(sorted_train_items, start=1)
    }
    item_mapping = {
        "pad_id": 0,
        "num_items": len(sorted_train_items),
        "raw_to_id": item_raw_to_id,
        "id_to_raw": item_id_to_raw,
    }

    user_raw_to_id = {
        str(raw_uid): user_id for user_id, raw_uid in enumerate(sorted_raw_users, start=1)
    }
    user_id_to_raw = {
        str(user_id): raw_uid for user_id, raw_uid in enumerate(sorted_raw_users, start=1)
    }
    user_mapping = {
        "num_users": len(sorted_raw_users),
        "raw_to_id": user_raw_to_id,
        "id_to_raw": user_id_to_raw,
    }

    splits: dict[str, dict] = {}
    for raw_uid, raw_train, raw_val, raw_test in raw_splits:
        mapped_uid = str(user_raw_to_id[str(raw_uid)])
        splits[mapped_uid] = {
            "train": [item_raw_to_id[str(mid)] for mid in raw_train],
            "val": item_raw_to_id.get(str(raw_val), None),
            "test": item_raw_to_id.get(str(raw_test), None),
        }

    return splits, item_mapping, user_mapping
