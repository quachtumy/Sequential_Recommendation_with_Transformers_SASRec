# Project: CineNext AI — Team 39
# File: src/models/sasrec.py
# Responsible Student: Hoàng Ngọc So
# Purpose: Causal self-attention Transformer model (SASRec) in PyTorch

import numpy as np
import torch
from torch import nn


class _SASRecBlock(nn.Module):
    """Single Pre-LN causal Transformer encoder block for SASRec."""

    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int,
        num_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.attn_norm = nn.LayerNorm(embedding_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_dropout = nn.Dropout(dropout)

        self.ffn_norm = nn.LayerNorm(embedding_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self.ffn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        non_pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply Pre-LN causal self-attention and FFN while keeping pads zeroed."""
        # Pre-LN causal self-attention sub-layer: x (B, L, D) -> (B, L, D)
        x_norm = self.attn_norm(x)
        attn_out, _ = self.attn(
            x_norm,
            x_norm,
            x_norm,
            attn_mask=attn_mask,
            key_padding_mask=None,
            need_weights=False,
        )
        x = (x + self.attn_dropout(attn_out)) * non_pad_mask.to(x.dtype)

        # Pre-LN point-wise feed-forward sub-layer: x (B, L, D) -> (B, L, D)
        x = (x + self.ffn_dropout(self.ffn(self.ffn_norm(x)))) * non_pad_mask.to(x.dtype)
        return x


class SASRec(nn.Module):
    """Self-Attentive Sequential Recommendation (SASRec) with Pre-LN causal blocks.

    Uses right-aligned positional embeddings so shorter left-padded histories
    produce identical representations at real item positions regardless of leading
    padding length, and pairs causal upper-triangular attention masking with a
    safe self-diagonal unmask on padded queries to guarantee NaN-free forward
    and backward passes even on all-padding rows.
    """

    def __init__(
        self,
        num_items: int,
        max_seq_len: int = 100,
        embedding_dim: int = 64,
        hidden_dim: int = 64,
        num_heads: int = 2,
        num_layers: int = 2,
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
        if isinstance(num_heads, bool) or int(num_heads) < 1:
            raise ValueError(f"num_heads must be >= 1, got {num_heads}")
        if int(embedding_dim) % int(num_heads) != 0:
            raise ValueError(
                f"embedding_dim ({embedding_dim}) must be divisible by num_heads ({num_heads})"
            )
        if isinstance(num_layers, bool) or int(num_layers) < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        if isinstance(dropout, bool) or not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")
        if isinstance(pad_id, bool) or int(pad_id) < 0 or int(pad_id) > int(num_items):
            raise ValueError(f"pad_id must be in [0, {num_items}], got {pad_id}")

        self.num_items = int(num_items)
        self.max_seq_len = int(max_seq_len)
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.pad_id = int(pad_id)

        self.item_emb = nn.Embedding(
            self.num_items + 1,
            self.embedding_dim,
            padding_idx=self.pad_id,
        )
        self.pos_emb = nn.Embedding(self.max_seq_len, self.embedding_dim)
        self.emb_dropout = nn.Dropout(self.dropout)
        self.blocks = nn.ModuleList(
            [
                _SASRecBlock(
                    embedding_dim=self.embedding_dim,
                    hidden_dim=self.hidden_dim,
                    num_heads=self.num_heads,
                    dropout=self.dropout,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.embedding_dim)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize parameters cleanly while keeping padding embedding strictly zero."""
        nn.init.normal_(self.item_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        with torch.no_grad():
            self.item_emb.weight[self.pad_id].zero_()

    def _build_attention_mask(self, input_ids: torch.LongTensor) -> torch.Tensor:
        """Build NaN-free causal + padding boolean mask of shape (B * num_heads, L, L)."""
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        # Upper-triangular True blocks future keys k > q so position q only sees <= q.
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=device),
            diagonal=1,
        )
        # Mask all padding key columns across queries so real tokens never attend to pad.
        pad_key_mask = (input_ids == self.pad_id).unsqueeze(1).expand(batch_size, seq_len, seq_len)
        attn_mask = causal_mask.unsqueeze(0) | pad_key_mask  # (B, L, L)

        # Unmask self-diagonal for padded query rows to prevent all-inf softmax NaNs
        # during forward and 0 * NaN gradients during backward.
        pad_query = (input_ids == self.pad_id).unsqueeze(2)  # (B, L, 1)
        diag = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0)  # (1, L, L)
        attn_mask = attn_mask & ~(pad_query & diag)

        # Expand per-batch masks across heads in (B, H, L, L) -> (B * H, L, L) order.
        return (
            attn_mask.unsqueeze(1)
            .expand(batch_size, self.num_heads, seq_len, seq_len)
            .reshape(batch_size * self.num_heads, seq_len, seq_len)
        )

    def forward(self, input_ids: torch.LongTensor) -> torch.FloatTensor:
        """Encode left-padded item IDs `(B, L)` into causal sequence states `(B, L, D)`."""
        if input_ids.ndim != 2:
            raise ValueError(
                f"Expected 2D input_ids (B, L), got shape {tuple(input_ids.shape)}"
            )

        batch_size, seq_len = input_ids.shape
        if seq_len < 1 or seq_len > self.max_seq_len:
            raise ValueError(
                f"Expected sequence length L in [1, {self.max_seq_len}], got {seq_len}"
            )

        # Right-align positional indices [max_seq_len - L .. max_seq_len - 1] so shorter
        # left-padded sequences assign the exact same positional embeddings to real items.
        positions = torch.arange(
            self.max_seq_len - seq_len,
            self.max_seq_len,
            device=input_ids.device,
        )  # (L,)

        # Scale item embeddings by sqrt(D) per Vaswani et al. / Kang & McAuley (2018).
        x = self.item_emb(input_ids) * (self.embedding_dim ** 0.5) + self.pos_emb(positions)  # (B, L, D)
        non_pad_mask = (input_ids != self.pad_id).unsqueeze(-1)  # (B, L, 1)
        x = self.emb_dropout(x) * non_pad_mask.to(x.dtype)

        if batch_size == 0:
            return x

        attn_mask = self._build_attention_mask(input_ids)  # (B * num_heads, L, L)
        for block in self.blocks:
            x = block(x, attn_mask=attn_mask, non_pad_mask=non_pad_mask)  # (B, L, D)

        # Apply final LayerNorm and re-zero padded coordinates to prevent bias drift.
        return self.final_norm(x) * non_pad_mask.to(x.dtype)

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
        # Compute full-catalog matmul in fp32 for numerical safety under CUDA AMP.
        logits = torch.matmul(last_repr.float(), self.item_emb.weight.float().t())  # (B, V)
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
            if not isinstance(item_id, bool)
            and 1 <= int(item_id) <= self.num_items
            and int(item_id) != self.pad_id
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
