"""Frequency-aware patch alignment."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrequencyAlignment(nn.Module):
    """Soft-masked patch alignment using a per-sample frequency anchor."""

    def __init__(self, dim: int, alpha: float = 10.0) -> None:
        super().__init__()
        self.dim = dim
        self.alpha = float(alpha)
        self.proj = nn.Linear(dim, dim)

    def forward(
        self,
        rgb_patches: torch.Tensor,
        band_features: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the soft-masked aggregate of patch features."""
        if rgb_patches.dim() != 3 or band_features.dim() != 3:
            raise ValueError("Expected 3D tensors for both inputs")
        b, l, d = rgb_patches.shape
        if d != self.dim:
            raise ValueError(f"Feature dim mismatch: expected {self.dim}, got {d}")

        anchor = self.proj(band_features.mean(dim=1))
        anchor_n = F.normalize(anchor, dim=-1).unsqueeze(1)
        patches_n = F.normalize(rgb_patches, dim=-1)

        cos_sim = (patches_n * anchor_n).sum(dim=-1)
        soft_mask = torch.sigmoid(self.alpha * cos_sim)

        weighted = rgb_patches * soft_mask.unsqueeze(-1)
        pooled = weighted.sum(dim=1) / (soft_mask.sum(dim=1, keepdim=True) + 1e-6)
        return pooled
