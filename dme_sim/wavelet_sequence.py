"""Temporal detector operating on stationary-wavelet feature channels."""

from __future__ import annotations

import torch
from torch import nn


class WaveletSequenceDetector(nn.Module):
    """Predict sample masks from a sequence of wavelet-derived features."""

    def __init__(self, input_channels: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(input_channels, 32, kernel_size=9, padding=4),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=9, padding=8, dilation=2),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=9, padding=16, dilation=4),
            nn.ReLU(),
            nn.Conv1d(64, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 1, kernel_size=1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(1)