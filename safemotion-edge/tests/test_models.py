"""Unit tests for model architectures."""

import pytest
import torch
import numpy as np


@pytest.fixture
def cfg():
    return {
        "project": {"seed": 42},
        "models": {
            "cnn1d": {
                "in_channels": 6, "filters": [32, 64], "kernel_size": 3,
                "dropout": 0.1, "num_classes": 3, "fc_hidden": 32,
            },
            "tcn": {
                "in_channels": 6, "num_channels": [32, 64],
                "kernel_size": 3, "dropout": 0.1, "num_classes": 3,
            },
            "risk_head": {"hidden": 32, "dropout": 0.1},
        },
    }


@pytest.fixture
def batch():
    """Batch of (8, 100, 6) windows."""
    return torch.randn(8, 100, 6)


def test_cnn1d_forward(cfg, batch):
    from safemotion.models.cnn1d import build_cnn1d
    model = build_cnn1d(cfg)
    out = model(batch)
    assert out.shape == (8, 3)


def test_cnn1d_embedding(cfg, batch):
    from safemotion.models.cnn1d import build_cnn1d
    model = build_cnn1d(cfg)
    emb = model.feature_embedding(batch)
    assert emb.ndim == 2
    assert emb.shape[0] == 8


def test_tcn_forward(cfg, batch):
    from safemotion.models.tcn import build_tcn
    model = build_tcn(cfg)
    out = model(batch)
    assert out.shape == (8, 3)


def test_tcn_embedding(cfg, batch):
    from safemotion.models.tcn import build_tcn
    model = build_tcn(cfg)
    emb = model.feature_embedding(batch)
    assert emb.ndim == 2
    assert emb.shape[0] == 8


def test_risk_head(cfg, batch):
    from safemotion.models.tcn import build_tcn
    from safemotion.models.risk_head import build_risk_head, BackboneWithRiskHead
    backbone = build_tcn(cfg)
    emb = backbone.feature_embedding(batch)
    emb_dim = emb.shape[-1]
    head = build_risk_head(cfg, emb_dim)
    combined = BackboneWithRiskHead(backbone, head)
    act_logits, risk_logit = combined(batch)
    assert act_logits.shape == (8, 3)
    assert risk_logit.shape == (8,)


def test_lookahead_labels():
    from safemotion.models.risk_head import build_lookahead_labels
    y = np.array([0, 0, 0, 1, 0, 0, 2, 0, 0, 0])
    labels = build_lookahead_labels(y, lookahead=2)
    # Windows 1 and 2 should be positive (fall at index 3 within lookahead)
    assert labels[1] == 1.0
    assert labels[2] == 1.0
    assert labels[0] == 0.0


def test_model_no_nan(cfg, batch):
    from safemotion.models.tcn import build_tcn
    model = build_tcn(cfg)
    out = model(batch)
    assert torch.isfinite(out).all(), "Model output contains NaN/Inf"
