# Project: CineNext AI — Team 39
# File: src/models/gru4rec.py
# Responsible Student: Quách Tú Mỹ
# Purpose: Padding-invariant GRU4Rec sequential PyTorch baseline model

import numpy as np
import torch
from torch import nn


class GRU4Rec(nn.Module):
    """Recurrent sequential recommender baseline using a unidirectional GRU.

    Differences from the original Hidasi et al. (2016) GRU4Rec formulation:
    1. Input framing: Operates on user-level chronological histories left-padded
       and left-truncated to ``max_seq_len`` (standard ``(B, L)`` mini-batches)
       rather than session-parallel mini-batches with carried hidden states.
    2. Dropout placement: Applies external dropout on item embeddings and GRU
       outputs because PyTorch ``nn.GRU`` ignores internal dropout when
       ``num_layers == 1``.
    3. Training objective: Trained with Adam and sampled binary cross-entropy
       over dot-product logits against ``item_emb`` (matching SASRec) for a
       controlled architectural comparison rather than TOP1/BPR ranking losses.
    """

    def __init__(
        self,
        num_items: int,
        max_seq_len: int = 100,
        embedding_dim: int = 64,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout: float = 0.2,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        if isinstance(num_items, bool) or int(num_items) < 1:
            raise ValueError(f"num_items must be >= 1, got {num_items}")
        if isinstance(max_seq_len, bool) or int(max_seq_len) < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len}")
        if isinstance(embedding_dim, bool) or int(embedding_dim) < 1:
            raise ValueError(f"embedding_dim must be >= 1, got {embedding_dim}")
        if isinstance(hidden_dim, bool) or int(hidden_dim) < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}")
        if isinstance(num_layers, bool) or int(num_layers) < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        if dropout < 0.0 or dropout >= 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")
        if isinstance(pad_id, bool) or int(pad_id) < 0 or int(pad_id) > int(num_items):
            raise ValueError(f"pad_id must be in [0, {num_items}], got {pad_id}")

        self.num_items = int(num_items)
        self.max_seq_len = int(max_seq_len)
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.pad_id = int(pad_id)

        self.item_emb = nn.Embedding(
            self.num_items + 1,
            self.embedding_dim,
            padding_idx=self.pad_id,
        )
        self.emb_dropout = nn.Dropout(self.dropout)
        self.gru = nn.GRU(
            input_size=self.embedding_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout if self.num_layers > 1 else 0.0,
        )
        self.out_dropout = nn.Dropout(self.dropout)
        self.out_proj: nn.Module = (
            nn.Linear(self.hidden_dim, self.embedding_dim)
            if self.hidden_dim != self.embedding_dim
            else nn.Identity()
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize parameters cleanly while keeping padding embedding strictly zero."""
        nn.init.normal_(self.item_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[self.pad_id].zero_()

        for name, param in self.gru.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

        if isinstance(self.out_proj, nn.Linear):
            nn.init.xavier_uniform_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)

    def forward(self, input_ids: torch.LongTensor) -> torch.FloatTensor:
        """Encode input item IDs `(B, L)` into hidden states `(B, L, D)`."""
        if input_ids.ndim != 2:
            raise ValueError(
                f"Expected 2D input_ids (B, L), got shape {tuple(input_ids.shape)}"
            )

        batch_size, seq_len = input_ids.shape
        # emb: (B, L, D)
        emb = self.emb_dropout(self.item_emb(input_ids))

        non_pad_mask = input_ids != self.pad_id
        lengths = non_pad_mask.sum(dim=1)
        active_indices = (lengths > 0).nonzero(as_tuple=True)[0]

        if active_indices.numel() == 0:
            # Return exact zeros while keeping graph connected for safe all-pad backward.
            zero_out = emb.new_zeros((batch_size, seq_len, self.embedding_dim))
            return zero_out + emb.sum() * 0.0

        act_lengths = lengths[active_indices]
        act_mask = non_pad_mask[active_indices]
        act_emb = emb[active_indices]
        max_len_act = int(act_lengths.max().item())

        # Left-align active tokens into packed_input (B_act, max_len_act, D) so
        # left-padding length never advances or drifts the GRU hidden state.
        row_idx, orig_col = act_mask.nonzero(as_tuple=True)
        left_col = (act_mask.long().cumsum(dim=1) - 1)[act_mask]

        packed_input = act_emb.new_zeros(
            (active_indices.numel(), max_len_act, self.embedding_dim)
        )
        packed_input[row_idx, left_col] = act_emb[row_idx, orig_col]

        packed = nn.utils.rnn.pack_padded_sequence(
            packed_input,
            act_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.gru(packed)
        # gru_out: (B_act, max_len_act, H)
        gru_out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=max_len_act,
        )
        # proj_out: (B_act, max_len_act, D)
        proj_out = self.out_proj(self.out_dropout(gru_out))

        # Scatter non-pad outputs back to their original coordinates; pads stay 0.0.
        output = proj_out.new_zeros((batch_size, seq_len, self.embedding_dim))
        output[active_indices[row_idx], orig_col] = proj_out[row_idx, left_col]
        return output

    def score_items(
        self,
        seq_repr: torch.FloatTensor,
        item_ids: torch.LongTensor,
    ) -> torch.FloatTensor:
        """Compute dot-product logits for `(B, L, D)&(B, L)->(B, L)` or `(B, D)&(B, C)->(B, C)`."""
        item_vecs = self.item_emb(item_ids)
        if seq_repr.ndim == 3 and item_ids.ndim == 2:
            if seq_repr.shape[:2] != item_ids.shape or seq_repr.shape[2] != self.embedding_dim:
                raise ValueError(
                    f"Shape mismatch: seq_repr {tuple(seq_repr.shape)} vs item_ids {tuple(item_ids.shape)}"
                )
            # (B, L, D) * (B, L, D) -> sum -> (B, L)
            return (seq_repr * item_vecs).sum(dim=-1)

        if seq_repr.ndim == 2 and item_ids.ndim == 2:
            if seq_repr.shape[0] != item_ids.shape[0] or seq_repr.shape[1] != self.embedding_dim:
                raise ValueError(
                    f"Shape mismatch: seq_repr {tuple(seq_repr.shape)} vs item_ids {tuple(item_ids.shape)}"
                )
            # (B, 1, D) * (B, C, D) -> sum -> (B, C)
            return (seq_repr.unsqueeze(1) * item_vecs).sum(dim=-1)

        raise ValueError(
            f"Unsupported shapes for score_items: seq_repr {tuple(seq_repr.shape)}, "
            f"item_ids {tuple(item_ids.shape)}"
        )

    def predict_all(self, input_ids: torch.LongTensor) -> torch.FloatTensor:
        """Score the full item vocabulary `(B, V)` from the final sequence position."""
        # last_repr: (B, D)
        last_repr = self.forward(input_ids)[:, -1, :]
        weight = self.item_emb.weight  # (V, D)
        # Match weight dtype so matmul remains safe under CUDA AMP autocast.
        logits = torch.matmul(last_repr.to(weight.dtype), weight.t())  # (B, V)
        logits[:, self.pad_id] = float("-inf")
        return logits

    def recommend(
        self,
        history: list[int],
        top_k: int = 10,
        exclude_seen: bool = True,
    ) -> list[tuple[int, float]]:
        """Generate top-k deterministic recommendations from a user item history."""
        if isinstance(top_k, bool) or int(top_k) < 0:
            raise ValueError(f"top_k must be >= 0, got {top_k}")
        top_k_int = int(top_k)
        if top_k_int == 0:
            return []

        valid_history = [
            int(item_id)
            for item_id in history
            if not isinstance(item_id, bool) and 1 <= int(item_id) <= self.num_items
        ]
        if len(valid_history) >= self.max_seq_len:
            seq = valid_history[-self.max_seq_len :]
        else:
            seq = [self.pad_id] * (self.max_seq_len - len(valid_history)) + valid_history

        device = self.item_emb.weight.device
        input_tensor = torch.tensor([seq], dtype=torch.long, device=device)

        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                scores = self.predict_all(input_tensor).squeeze(0).detach().cpu().numpy()
        finally:
            self.train(was_training)

        scores = scores.astype(np.float64, copy=True)
        scores[self.pad_id] = -np.inf
        if exclude_seen:
            for item_id in valid_history:
                scores[item_id] = -np.inf

        eligible_count = int(np.sum(np.isfinite(scores)))
        if eligible_count == 0:
            return []

        k = min(top_k_int, eligible_count)
        item_ids = np.arange(self.num_items + 1, dtype=np.int64)
        ranked_ids = np.lexsort((item_ids, -scores))
        return [(int(item_id), float(scores[item_id])) for item_id in ranked_ids[:k]]
