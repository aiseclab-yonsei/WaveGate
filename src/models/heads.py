"""Classification head modules used by all model variants."""

from __future__ import annotations

import torch
import torch.nn as nn


class BinaryHead(nn.Module):
    """Single linear head for live/attack binary classification."""

    def __init__(self, in_features: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(in_features, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.drop(x))


class MultiClassHead(nn.Module):
    """Multi-class head for domain or attack-type classification."""

    def __init__(self, in_features: int, num_classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.drop(x))
