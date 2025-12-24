"""Short-horizon risk prediction head.

Takes the frozen feature embedding from a trained backbone (TCN/CNN1D) and
predicts: "Will a high-risk or fall event occur in the next N windows?"

This is the predictive analytics component that distinguishes SafeMotion
from a plain classifier — we forecast risk before the event, not just detect.

Architecture:
    Backbone embedding → Linear → GELU → Dropout → Sigmoid output.

Training strategy:
    - Backbone weights are frozen during risk-head training.
    - Labels are created by look-ahead: window i is positive if any of
      windows [i+1 … i+lookahead] carries a risk_label ≥ 1.
    - Binary cross-entropy loss with positive-class weighting to handle
      severe class imbalance (falls are rare).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn


class RiskPredictionHead(nn.Module):
    """Binary risk forecast head on top of a frozen backbone.

    Parameters
    ----------
    embedding_dim: output dimension of the backbone's feature_embedding()
    hidden:        hidden units in the intermediate layer
    dropout:       dropout rate
    """

    def __init__(
        self,
        embedding_dim: int,
        hidden: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embedding_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        """Return logits (squeeze to 1-D before sigmoid at inference)."""
        return self.net(emb).squeeze(-1)


class BackboneWithRiskHead(nn.Module):
    """Wraps backbone + risk head into a single inference model.

    At runtime both modules run in one forward pass, enabling ONNX export
    and edge deployment as a single graph.
    """

    def __init__(self, backbone: nn.Module, risk_head: RiskPredictionHead) -> None:
        super().__init__()
        self.backbone = backbone
        self.risk_head = risk_head

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (activity_logits, risk_logit)."""
        emb = self.backbone.feature_embedding(x)
        activity_logits = self.backbone.classifier(emb)
        risk_logit = self.risk_head(emb)
        return activity_logits, risk_logit


def build_lookahead_labels(
    risk_labels: np.ndarray,
    lookahead: int = 3,
) -> np.ndarray:
    """Create binary look-ahead labels for risk forecasting.

    A window i is labelled 1 if any window in [i+1 … i+lookahead]
    has risk_label ≥ 1.

    Parameters
    ----------
    risk_labels: (n_windows,) array of {0, 1, 2}
    lookahead:   number of future windows to scan

    Returns
    -------
    (n_windows,) binary array; last `lookahead` windows get label 0.
    """
    n = len(risk_labels)
    lookahead_labels = np.zeros(n, dtype=np.float32)
    for i in range(n - lookahead):
        future = risk_labels[i + 1 : i + 1 + lookahead]
        if (future >= 1).any():
            lookahead_labels[i] = 1.0
    return lookahead_labels


def build_risk_head(cfg: dict[str, Any], embedding_dim: int) -> RiskPredictionHead:
    rh_cfg = cfg.get("models", {}).get("risk_head", {})
    return RiskPredictionHead(
        embedding_dim=embedding_dim,
        hidden=rh_cfg.get("hidden", 64),
        dropout=rh_cfg.get("dropout", 0.2),
    )
