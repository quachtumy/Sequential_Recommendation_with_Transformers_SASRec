# Project: CineNext AI — Team 39
# File: src/training/sequence_dataset.py
# Responsible Student: Hoàng Ngọc So
# Purpose: PyTorch Dataset producing padded (input_ids, pos_ids, neg_ids) training tensors

from collections.abc import Callable

import numpy as np
import torch
from torch.utils.data import Dataset


def _sort_user_key(user_id: str | int) -> tuple[int, int, str]:
    """Order numeric user IDs ascending before non-numeric string IDs."""
    if isinstance(user_id, int) and not isinstance(user_id, bool):
        return (0, user_id, "")
    if isinstance(user_id, str) and user_id.isdigit():
        return (0, int(user_id), user_id)
    return (1, 0, str(user_id))


class SequenceDataset(Dataset):
    """Next-item training dataset producing aligned (input_ids, pos_ids, neg_ids) tensors.

    Padding and negative-sampling functions are injected as callables so this module
    remains decoupled from sibling single-job modules under ``src/data/``.
    """

    def __init__(
        self,
        train_sequences: dict[str, list[int]] | dict[int, list[int]],
        num_items: int,
        max_seq_len: int,
        pad_fn: Callable[[list[int], int, int], list[int]],
        sample_neg_fn: Callable[
            [int, set[int] | frozenset[int], int, np.random.Generator | None],
            list[int],
        ],
        seed: int = 42,
        pad_id: int = 0,
    ) -> None:
        if num_items < 1:
            raise ValueError(f"num_items must be >= 1, got {num_items}")
        if max_seq_len < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len}")
        if seed < 0:
            raise ValueError(f"seed must be >= 0, got {seed}")
        if not callable(pad_fn):
            raise TypeError("pad_fn must be callable")
        if not callable(sample_neg_fn):
            raise TypeError("sample_neg_fn must be callable")

        self.num_items = int(num_items)
        self.max_seq_len = int(max_seq_len)
        self.pad_fn = pad_fn
        self.sample_neg_fn = sample_neg_fn
        self.seed = int(seed)
        self.pad_id = int(pad_id)
        self.epoch = 0
        self.skipped_short_users = 0

        self.user_ids: list[str | int] = []
        self.train_seqs: list[list[int]] = []
        self.forbidden_sets: list[frozenset[int]] = []

        for user_id in sorted(train_sequences.keys(), key=_sort_user_key):
            seq = train_sequences[user_id]
            if len(seq) < 2:
                # Users with fewer than 2 training items have no (input, next-item) pair.
                self.skipped_short_users += 1
                continue
            clean_seq = [int(item_id) for item_id in seq]
            self.user_ids.append(user_id)
            self.train_seqs.append(clean_seq)
            # Strictly training items only — never pass held-out val/test targets here.
            self.forbidden_sets.append(frozenset(clean_seq))

    def set_epoch(self, epoch: int) -> None:
        """Set epoch index so negative sampling varies reproducibly across epochs."""
        if epoch < 0:
            raise ValueError(f"epoch must be >= 0, got {epoch}")
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.train_seqs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if idx < 0:
            idx += len(self.train_seqs)
        if idx < 0 or idx >= len(self.train_seqs):
            raise IndexError(
                f"Index {idx} out of range for SequenceDataset of size {len(self.train_seqs)}"
            )

        seq = self.train_seqs[idx]
        forbidden_set = self.forbidden_sets[idx]

        # Shift by one step: seq[:-1] predicts seq[1:], both left-padded/truncated to (L,).
        input_ids = self.pad_fn(seq[:-1], self.max_seq_len, self.pad_id)
        pos_ids = self.pad_fn(seq[1:], self.max_seq_len, self.pad_id)

        num_valid = sum(1 for item_id in pos_ids if item_id != self.pad_id)
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + idx)
        negs = self.sample_neg_fn(self.num_items, forbidden_set, num_valid, rng)
        neg_ids = self.pad_fn(negs, self.max_seq_len, self.pad_id)

        return {
            # Each tensor has shape (L,); DataLoader collates batches to (B, L).
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "pos_ids": torch.tensor(pos_ids, dtype=torch.long),
            "neg_ids": torch.tensor(neg_ids, dtype=torch.long),
        }
