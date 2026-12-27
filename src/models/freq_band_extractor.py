"""Frequency band feature extractor for the FFT branch."""
from __future__ import annotations

import torch
import torch.nn as nn


class FrequencyBandExtractor(nn.Module):
    """Bin spatial feature map positions by radial distance into 3 frequency bands."""

    def __init__(
        self,
        feat_dim: int,
        low_thresh: float = 0.33,
        high_thresh: float = 0.66,
    ) -> None:
        super().__init__()
        if not (0.0 < low_thresh < high_thresh < 1.0):
            raise ValueError(
                f"Require 0 < low_thresh < high_thresh < 1, "
                f"got low={low_thresh}, high={high_thresh}"
            )
        self.feat_dim = feat_dim
        self.low_thresh = low_thresh
        self.high_thresh = high_thresh
        self.norm = nn.LayerNorm(feat_dim)

    @staticmethod
    def _build_band_masks(h: int, w: int, low: float, high: float, device) -> torch.Tensor:
        """Return a (3, H, W) bool tensor where channel i is True for positions."""
        ys = torch.arange(h, device=device, dtype=torch.float32) - (h - 1) / 2.0
        xs = torch.arange(w, device=device, dtype=torch.float32) - (w - 1) / 2.0
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        radius = torch.sqrt(yy * yy + xx * xx)
        max_r = torch.sqrt(torch.tensor((h - 1) ** 2 + (w - 1) ** 2, dtype=torch.float32) / 4.0)
        max_r = max_r.to(device).clamp(min=1e-6)
        norm_r = radius / max_r
        low_mask = norm_r < low
        high_mask = norm_r >= high
        mid_mask = (~low_mask) & (~high_mask)
        return torch.stack([low_mask, mid_mask, high_mask], dim=0)

    def forward(self, feat_map: torch.Tensor) -> torch.Tensor:
        """Pool a spatial feature map into 3 band tokens."""
        if feat_map.dim() != 4:
            raise ValueError(f"Expected 4D feature map (B,C,H,W), got {feat_map.shape}")
        b, c, h, w = feat_map.shape
        if c != self.feat_dim:
            raise ValueError(f"Channel mismatch: expected {self.feat_dim}, got {c}")

        masks = self._build_band_masks(h, w, self.low_thresh, self.high_thresh, feat_map.device)
        bands: list[torch.Tensor] = []
        flat = feat_map.flatten(2)
        for i in range(3):
            mask = masks[i].flatten().to(feat_map.dtype)
            count = mask.sum().clamp(min=1.0)
            band_i = (flat * mask.unsqueeze(0).unsqueeze(0)).sum(dim=2) / count
            bands.append(band_i)
        out = torch.stack(bands, dim=1)
        return self.norm(out)
