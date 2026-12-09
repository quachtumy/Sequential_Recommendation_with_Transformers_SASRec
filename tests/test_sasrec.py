# Project: CineNext AI — Team 39
# File: tests/test_sasrec.py
# Responsible Student: Hoàng Ngọc So
# Purpose: Unit tests for SASRec causal mask, zero future leakage, padding safety, and config

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml

from src.models.sasrec import SASRec

REPO_ROOT = Path(__file__).resolve().parent.parent
SASREC_CONFIG_PATH = REPO_ROOT / "configs" / "sasrec.yaml"


def test_sasrec_validation_and_shapes_and_pad_masking() -> None:
    """Verify constructor validation, output tensor shapes, pad zeroing, and predict_all masking."""
    with pytest.raises(ValueError):
        SASRec(num_items=0)
    with pytest.raises(ValueError):
        SASRec(num_items=10, max_seq_len=0)
    with pytest.raises(ValueError):
        SASRec(num_items=10, embedding_dim=15, num_heads=2)
    with pytest.raises(ValueError):
        SASRec(num_items=10, num_layers=0)
    with pytest.raises(ValueError):
        SASRec(num_items=10, dropout=1.0)
    with pytest.raises(ValueError):
        SASRec(num_items=10, pad_id=11)

    torch.manual_seed(42)
    model = SASRec(
        num_items=20,
        max_seq_len=8,
        embedding_dim=16,
        hidden_dim=32,
        num_heads=2,
        num_layers=2,
        dropout=0.2,
        pad_id=0,
    )
    assert torch.equal(model.item_emb.weight[0], torch.zeros(16))

    model.eval()
    input_ids = torch.tensor([[0, 0, 3, 7, 12], [1, 2, 4, 8, 16]], dtype=torch.long)
    seq_repr = model(input_ids)
    assert seq_repr.shape == (2, 5, 16)
    assert torch.isfinite(seq_repr).all()

    pos_ids = torch.tensor([[0, 0, 7, 12, 15], [2, 4, 8, 16, 19]], dtype=torch.long)
    seq_scores = model.score_items(seq_repr, pos_ids)
    assert seq_scores.shape == (2, 5)
    assert torch.isfinite(seq_scores).all()

    cand_ids = torch.tensor([[5, 6, 7], [10, 11, 12]], dtype=torch.long)
    cand_scores = model.score_items(seq_repr[:, -1, :], cand_ids)
    assert cand_scores.shape == (2, 3)
    assert torch.isfinite(cand_scores).all()

    all_logits = model.predict_all(input_ids)
    assert all_logits.shape == (2, 21)
    assert torch.isneginf(all_logits[:, 0]).all()
    assert torch.isfinite(all_logits[:, 1:]).all()

    # Validate sequence length bounds and score_items mismatch guards.
    with pytest.raises(ValueError):
        model(torch.tensor([1, 2, 3], dtype=torch.long))
    with pytest.raises(ValueError):
        model(torch.empty((2, 0), dtype=torch.long))
    with pytest.raises(ValueError):
        model(torch.ones((2, 9), dtype=torch.long))
    with pytest.raises(ValueError):
        model.score_items(seq_repr, torch.ones((2, 4), dtype=torch.long))


def test_sasrec_future_leakage_forward_and_gradient() -> None:
    """Verify strictly zero forward and gradient leakage from future positions t' > t."""
    torch.manual_seed(17)
    model = SASRec(
        num_items=40,
        max_seq_len=12,
        embedding_dim=16,
        hidden_dim=32,
        num_heads=2,
        num_layers=2,
        dropout=0.2,
        pad_id=0,
    )
    model.eval()

    # Forward test: mutating any future token t' > t yields bit-for-bit identical states <= t.
    base_seq = torch.tensor(
        [[0, 0, 3, 7, 11, 15, 19, 23], [2, 4, 6, 8, 10, 12, 14, 16]],
        dtype=torch.long,
    )
    for t in range(2, base_seq.shape[1] - 1):
        mutated = base_seq.clone()
        mutated[:, t + 1 :] = torch.tensor([31, 33, 35, 37, 39][: base_seq.shape[1] - t - 1])
        with torch.no_grad():
            rep_base = model(base_seq)
            rep_mut = model(mutated)
        max_diff = (rep_base[:, : t + 1, :] - rep_mut[:, : t + 1, :]).abs().max().item()
        assert max_diff == 0.0
        assert not torch.allclose(rep_base[:, t + 1 :, :], rep_mut[:, t + 1 :, :])

    # Gradient test 1: distinct item/position IDs at t' > t receive strictly zero weight grad.
    model.zero_grad(set_to_none=True)
    seq = torch.tensor([[0, 3, 7, 11, 15, 19]], dtype=torch.long)  # L=6 -> positions 6..11
    t_cut = 2  # item 7 at seq index 2 (right-aligned pos_emb index 8)
    out = model(seq)
    loss = (out[:, t_cut, :] ** 2).sum()
    loss.backward()

    assert model.item_emb.weight.grad is not None
    assert model.pos_emb.weight.grad is not None
    assert torch.equal(model.item_emb.weight.grad[0], torch.zeros(16))
    for future_item in (11, 15, 19):
        assert torch.equal(model.item_emb.weight.grad[future_item], torch.zeros(16))
    for past_item in (3, 7):
        assert model.item_emb.weight.grad[past_item].abs().sum().item() > 0.0

    # Right-aligned positional indices for seq indices 3, 4, 5 are 9, 10, 11.
    assert torch.equal(model.pos_emb.weight.grad[9:], torch.zeros((3, 16)))
    assert model.pos_emb.weight.grad[6:9].abs().sum().item() > 0.0

    # Gradient test 2: hook on item_emb output catches repeated IDs at t' > t.
    captured: list[torch.Tensor] = []

    def _capture_emb(_mod: torch.nn.Module, _inp: tuple[torch.Tensor, ...], emb_out: torch.Tensor) -> None:
        emb_out.retain_grad()
        captured.append(emb_out)

    handle = model.item_emb.register_forward_hook(_capture_emb)
    try:
        model.zero_grad(set_to_none=True)
        repeated = torch.tensor([[5, 5, 5, 5, 5]], dtype=torch.long)
        rep_out = model(repeated)
        (rep_out[:, 1, :] ** 2).sum().backward()
        emb_grad = captured[0].grad
        assert emb_grad is not None
        assert torch.equal(emb_grad[:, 2:, :], torch.zeros_like(emb_grad[:, 2:, :]))
        assert emb_grad[:, :2, :].abs().sum().item() > 0.0
    finally:
        handle.remove()


def test_sasrec_strict_left_padding_invariance() -> None:
    """Verify [5, 8], [0, 0, 5, 8], and [0, 0, 0, 0, 5, 8] yield identical real outputs."""
    torch.manual_seed(9)
    model = SASRec(
        num_items=25,
        max_seq_len=10,
        embedding_dim=16,
        hidden_dim=32,
        num_heads=2,
        num_layers=2,
        dropout=0.2,
        pad_id=0,
    )
    model.eval()

    no_pad = torch.tensor([[5, 8]], dtype=torch.long)
    pad_two = torch.tensor([[0, 0, 5, 8]], dtype=torch.long)
    pad_four = torch.tensor([[0, 0, 0, 0, 5, 8]], dtype=torch.long)

    with torch.no_grad():
        out_none = model(no_pad)
        out_two = model(pad_two)
        out_four = model(pad_four)
        logits_none = model.predict_all(no_pad)
        logits_four = model.predict_all(pad_four)

    assert torch.equal(out_two[:, :2, :], torch.zeros_like(out_two[:, :2, :]))
    assert torch.equal(out_four[:, :4, :], torch.zeros_like(out_four[:, :4, :]))
    torch.testing.assert_close(out_none, out_two[:, -2:, :], atol=1e-5, rtol=0.0)
    torch.testing.assert_close(out_none, out_four[:, -2:, :], atol=1e-5, rtol=0.0)
    torch.testing.assert_close(logits_none[:, 1:], logits_four[:, 1:], atol=1e-5, rtol=0.0)


def test_sasrec_all_padding_and_heavily_padded_safety_cpu_and_cuda_amp() -> None:
    """Verify all-pad and heavily padded sequences produce finite outputs and grads on CPU and CUDA+AMP."""
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for device in devices:
        torch.manual_seed(23)
        model = SASRec(
            num_items=20,
            max_seq_len=8,
            embedding_dim=16,
            hidden_dim=32,
            num_heads=2,
            num_layers=2,
            dropout=0.2,
            pad_id=0,
        ).to(device)
        use_amp = device.type == "cuda"

        # Pure all-padding batch: zero representations, -inf at pad_id, finite grads.
        all_pad = torch.zeros((2, 4), dtype=torch.long, device=device)
        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
            out_all_pad = model(all_pad)
            logits_all_pad = model.predict_all(all_pad)

        assert torch.isfinite(out_all_pad).all()
        assert torch.equal(out_all_pad, torch.zeros_like(out_all_pad))
        assert torch.isneginf(logits_all_pad[:, 0]).all()
        assert torch.equal(logits_all_pad[:, 1:], torch.zeros((2, 20), device=device))

        # Mixed all-pad + heavily padded batch in train mode under AMP.
        model.train()
        model.zero_grad(set_to_none=True)
        mixed = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 7]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            out_mixed = model(mixed)
            loss = out_mixed.sum()
        assert torch.isfinite(out_mixed).all()
        assert torch.equal(out_mixed[0], torch.zeros((4, 16), device=device, dtype=out_mixed.dtype))
        assert torch.equal(out_mixed[1, :3, :], torch.zeros((3, 16), device=device, dtype=out_mixed.dtype))
        loss.backward()
        for param in model.parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all()
        assert torch.equal(model.item_emb.weight.grad[0], torch.zeros(16, device=device))


def test_sasrec_training_bce_loss_sanity_cpu_and_cuda_amp() -> None:
    """Verify synthetic sampled BCE training decreases loss with finite grads and zero pad_emb."""
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for device in devices:
        torch.manual_seed(42)
        model = SASRec(
            num_items=30,
            max_seq_len=10,
            embedding_dim=16,
            hidden_dim=32,
            num_heads=2,
            num_layers=2,
            dropout=0.1,
            pad_id=0,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
        use_amp = device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        input_ids = torch.tensor(
            [[0, 0, 2, 5, 9, 12], [1, 3, 7, 11, 15, 18]],
            dtype=torch.long,
            device=device,
        )
        pos_ids = torch.tensor(
            [[0, 0, 5, 9, 12, 14], [3, 7, 11, 15, 18, 22]],
            dtype=torch.long,
            device=device,
        )
        neg_ids = torch.tensor(
            [[0, 0, 4, 6, 10, 13], [2, 8, 12, 16, 20, 25]],
            dtype=torch.long,
            device=device,
        )
        valid_mask = pos_ids != 0

        losses: list[float] = []
        model.train()
        for _ in range(15):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                seq_repr = model(input_ids)
                pos_logits = model.score_items(seq_repr, pos_ids)
                neg_logits = model.score_items(seq_repr, neg_ids)
                all_logits = torch.cat([pos_logits[valid_mask], neg_logits[valid_mask]], dim=0)
                all_targets = torch.cat(
                    [
                        torch.ones(int(valid_mask.sum().item()), device=device),
                        torch.zeros(int(valid_mask.sum().item()), device=device),
                    ],
                    dim=0,
                )
                loss = F.binary_cross_entropy_with_logits(all_logits, all_targets)

            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            for param in model.parameters():
                if param.grad is not None:
                    assert torch.isfinite(param.grad).all()
            assert torch.equal(model.item_emb.weight[0], torch.zeros(16, device=device))
            losses.append(float(loss.item()))

        assert losses[-1] < losses[0]


def test_sasrec_recommend_masking_tiebreak_and_mode_restore() -> None:
    """Verify recommend() masks pad/full history, breaks ties deterministically, and restores mode."""
    model = SASRec(
        num_items=6,
        max_seq_len=3,
        embedding_dim=8,
        hidden_dim=8,
        num_heads=2,
        num_layers=2,
        dropout=0.2,
    )
    model.train()

    with torch.no_grad():
        for param in model.parameters():
            param.zero_()

    # Item 1 is truncated from the 3-step window yet must still be masked when exclude_seen=True.
    recs = model.recommend(history=[0, 1, 2, 3, 4, 99], top_k=5, exclude_seen=True)
    assert recs == [(5, 0.0), (6, 0.0)]
    assert model.training is True

    recs_unmasked = model.recommend(history=[1, 2], top_k=3, exclude_seen=False)
    assert recs_unmasked == [(1, 0.0), (2, 0.0), (3, 0.0)]

    assert model.recommend(history=[1, 2, 3, 4, 5, 6], top_k=5, exclude_seen=True) == []
    assert model.recommend(history=[1, 2], top_k=0) == []

    model.eval()
    _ = model.recommend(history=[], top_k=2)
    assert model.training is False


def test_sasrec_config_loads_cleanly() -> None:
    """Verify configs/sasrec.yaml parses cleanly and satisfies all hyperparameter contracts."""
    assert SASREC_CONFIG_PATH.is_file()
    with SASREC_CONFIG_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    expected = {
        "model_name": "sasrec",
        "max_seq_len": 200,
        "embedding_dim": 128,
        "hidden_dim": 128,
        "num_heads": 2,
        "num_layers": 2,
        "dropout": 0.2,
        "batch_size": 128,
        "learning_rate": 0.001,
        "optimizer": "adam",
        "max_epochs": 100,
        "patience": 10,
        "num_negatives": 1,
        "seed": 42,
        "use_amp": True,
        "eval_batch_size": 256,
    }
    assert isinstance(cfg, dict)
    for key, expected_val in expected.items():
        assert key in cfg
        assert cfg[key] == expected_val
    assert cfg["embedding_dim"] % cfg["num_heads"] == 0

    model = SASRec(
        num_items=20,
        max_seq_len=cfg["max_seq_len"],
        embedding_dim=cfg["embedding_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
    )
    assert model.max_seq_len == 200
    assert model.embedding_dim == 128
    assert model.hidden_dim == 128
