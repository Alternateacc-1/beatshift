"""Small 1D CNN on the beat window, with an RR-feature branch joined before the head.

Waveform branch: four conv blocks (16, 32, 64, 64 channels) and a global average over
time, giving 64 numbers. RR branch: one linear layer to 16 numbers (6 RR inputs offline,
3 causal). Head: dropout, 80 -> 32 -> 4 class logits (N, S, V, F).
"""

import torch
from torch import nn


def conv_block(in_ch: int, out_ch: int, kernel: int, pool: bool = True) -> nn.Sequential:
    """Conv1d (same length) - BatchNorm - ReLU, then optionally MaxPool by 2."""
    layers = [
        nn.Conv1d(in_ch, out_ch, kernel, padding=kernel // 2),
        nn.BatchNorm1d(out_ch),
        nn.ReLU(),
    ]
    if pool:
        layers.append(nn.MaxPool1d(2))
    return nn.Sequential(*layers)


class BeatCNN(nn.Module):
    """Classifies one 252-sample beat window plus its RR features into N, S, V, F."""

    def __init__(self, n_rr: int, dropout: float):
        super().__init__()
        self.waveform = nn.Sequential(
            conv_block(1, 16, 7),
            conv_block(16, 32, 5),
            conv_block(32, 64, 5),
            conv_block(64, 64, 3, pool=False),
        )
        self.rr = nn.Sequential(nn.Linear(n_rr, 16), nn.ReLU())
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(64 + 16, 32), nn.ReLU(), nn.Linear(32, 4)
        )

    def forward(self, window: torch.Tensor, rr: torch.Tensor) -> torch.Tensor:
        """window: (n, 1, 252), rr: (n, n_rr) standardised; returns (n, 4) logits."""
        # Mean over time rather than AdaptiveAvgPool1d, whose CUDA backward is on
        # PyTorch's list of non-deterministic operations for the 2-D case.
        wave = self.waveform(window).mean(dim=-1)
        return self.head(torch.cat([wave, self.rr(rr)], dim=1))


def parameter_count(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
