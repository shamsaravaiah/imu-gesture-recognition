"""1-D Convolutional Neural Network for IMU time-series classification.

Architecture:
    Conv1D blocks (with BatchNorm + GELU + Dropout) →
    Global Average Pooling →
    Fully connected head →
    Activity/risk classification output.

Design choices documented:
- GELU over ReLU: smoother gradients, better on short time-series.
- Global Average Pooling: makes the model length-agnostic at inference;
  important because real-world windows may vary slightly.
- BatchNorm before activation: empirically more stable for time-series.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Conv1D → BatchNorm → GELU → Dropout."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 5,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CNN1D(nn.Module):
    """Stacked 1-D CNN for multi-class IMU classification.

    Parameters
    ----------
    in_channels: number of sensor channels (e.g. 6 for acc+gyro)
    filters:     output channels per conv block
    kernel_size: conv kernel size (same for all blocks)
    dropout:     dropout rate
    num_classes: output classes
    fc_hidden:   FC hidden dimension
    """

    def __init__(
        self,
        in_channels: int = 6,
        filters: list[int] | None = None,
        kernel_size: int = 5,
        dropout: float = 0.3,
        num_classes: int = 3,
        fc_hidden: int = 128,
    ) -> None:
        super().__init__()
        if filters is None:
            filters = [64, 128, 256]

        layers: list[nn.Module] = []
        prev_ch = in_channels
        for out_ch in filters:
            layers.append(ConvBlock(prev_ch, out_ch, kernel_size, dropout))
            prev_ch = out_ch

        self.conv_stack = nn.Sequential(*layers)
        self.gap = nn.AdaptiveAvgPool1d(1)

        self.classifier = nn.Sequential(
            nn.Linear(prev_ch, fc_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) → need (B, C, T) for Conv1d
        x = x.permute(0, 2, 1)
        x = self.conv_stack(x)              # (B, last_filter, T)
        x = self.gap(x).squeeze(-1)         # (B, last_filter)
        return self.classifier(x)           # (B, num_classes)

    def feature_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Return the GAP embedding (useful for transfer / risk head)."""
        x = x.permute(0, 2, 1)
        x = self.conv_stack(x)
        return self.gap(x).squeeze(-1)


def build_cnn1d(cfg: dict[str, Any]) -> CNN1D:
    model_cfg = cfg.get("models", {}).get("cnn1d", {})
    return CNN1D(
        in_channels=model_cfg.get("in_channels", 6),
        filters=model_cfg.get("filters", [64, 128, 256]),
        kernel_size=model_cfg.get("kernel_size", 5),
        dropout=model_cfg.get("dropout", 0.3),
        num_classes=model_cfg.get("num_classes", 3),
        fc_hidden=model_cfg.get("fc_hidden", 128),
    )
