"""Temporal Convolutional Network (TCN) for IMU time-series.

TCNs use dilated causal convolutions with residual connections, giving:
- Receptive field that grows exponentially with depth without RNNs.
- Fully parallelisable (unlike LSTM/GRU) → faster training and inference.
- Naturally suited to edge deployment due to fixed compute graph.

Reference: Bai, Kolter & Koltun (2018) "An Empirical Evaluation of Generic
Convolutional and Recurrent Networks for Sequence Modelling."
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.nn.utils import weight_norm


class TemporalBlock(nn.Module):
    """Single dilated causal residual block.

    Two weight-normed causal Conv1d layers with:
    - Dilation to expand receptive field.
    - Chomp1d to enforce causal padding (no future leakage).
    - Residual connection with optional 1×1 projection.
    """

    def __init__(
        self,
        n_inputs: int,
        n_outputs: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation

        self.conv1 = weight_norm(
            nn.Conv1d(n_inputs, n_outputs, kernel_size, dilation=dilation, padding=padding)
        )
        self.chomp1 = _Chomp1d(padding)
        self.relu1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = weight_norm(
            nn.Conv1d(n_outputs, n_outputs, kernel_size, dilation=dilation, padding=padding)
        )
        self.chomp2 = _Chomp1d(padding)
        self.relu2 = nn.GELU()
        self.drop2 = nn.Dropout(dropout)

        self.net = nn.Sequential(
            self.conv1, self.chomp1, self.relu1, self.drop1,
            self.conv2, self.chomp2, self.relu2, self.drop2,
        )

        # 1×1 conv to match channels for residual when needed
        self.downsample = (
            nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        )
        self.activation = nn.GELU()
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.conv1.weight, 0, 0.01)
        nn.init.normal_(self.conv2.weight, 0, 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.activation(out + res)


class _Chomp1d(nn.Module):
    """Remove trailing padding to ensure causality."""

    def __init__(self, chomp_size: int) -> None:
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, : -self.chomp_size].contiguous()


class TCN(nn.Module):
    """Temporal Convolutional Network for IMU classification.

    Parameters
    ----------
    in_channels:  sensor channels
    num_channels: list of output channels per temporal block
    kernel_size:  conv kernel (same across all blocks)
    dropout:      dropout rate
    num_classes:  output classes
    """

    def __init__(
        self,
        in_channels: int = 6,
        num_channels: list[int] | None = None,
        kernel_size: int = 3,
        dropout: float = 0.2,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        if num_channels is None:
            num_channels = [64, 128, 128, 64]

        blocks: list[nn.Module] = []
        for i, out_ch in enumerate(num_channels):
            in_ch = in_channels if i == 0 else num_channels[i - 1]
            dilation = 2**i
            blocks.append(
                TemporalBlock(in_ch, out_ch, kernel_size, dilation, dropout)
            )

        self.network = nn.Sequential(*blocks)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(num_channels[-1], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        x = x.permute(0, 2, 1)          # → (B, C, T)
        x = self.network(x)              # → (B, last_ch, T)
        x = self.gap(x).squeeze(-1)      # → (B, last_ch)
        return self.classifier(x)        # → (B, num_classes)

    def feature_embedding(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)
        x = self.network(x)
        return self.gap(x).squeeze(-1)


def build_tcn(cfg: dict[str, Any]) -> TCN:
    model_cfg = cfg.get("models", {}).get("tcn", {})
    return TCN(
        in_channels=model_cfg.get("in_channels", 6),
        num_channels=model_cfg.get("num_channels", [64, 128, 128, 64]),
        kernel_size=model_cfg.get("kernel_size", 3),
        dropout=model_cfg.get("dropout", 0.2),
        num_classes=model_cfg.get("num_classes", 3),
    )
