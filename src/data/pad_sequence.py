# Project: CineNext AI — Team 39
# File: src/data/pad_sequence.py
# Owner: @data
# Responsible Student: Quách Tú Mỹ
# Purpose: Left-pad and left-truncate item sequences to fixed max_seq_len

def pad_sequence(sequence: list[int], max_seq_len: int, pad_id: int = 0) -> list[int]:
    """Left-truncate or left-pad a sequence of item IDs to exact length max_seq_len."""
    if max_seq_len < 1:
        raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len}")

    if len(sequence) >= max_seq_len:
        return [int(item_id) for item_id in sequence[-max_seq_len:]]

    pad_count = max_seq_len - len(sequence)
    return [int(pad_id)] * pad_count + [int(item_id) for item_id in sequence]
