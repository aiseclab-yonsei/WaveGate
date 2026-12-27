from __future__ import annotations

import torch
import torch.nn as nn


class ConcatFusion(nn.Module):

    def forward(self, rgb_feat: torch.Tensor, fft_feat: torch.Tensor) -> torch.Tensor:
        return torch.cat([rgb_feat, fft_feat], dim=-1)


class GatedFusion(nn.Module):

    def __init__(self, feat_dim: int) -> None:
        super().__init__()
        self.gate_fc = nn.Linear(feat_dim * 2, feat_dim)

    def forward(self, rgb_feat: torch.Tensor, fft_feat: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.gate_fc(torch.cat([rgb_feat, fft_feat], dim=-1)))
        self.last_gate_mean = float(gate.detach().mean())
        return gate * rgb_feat + (1.0 - gate) * fft_feat


class ConcatProjFusion(nn.Module):

    def __init__(self, feat_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(feat_dim * 2, feat_dim)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([a, b], dim=-1))


class AverageFusion(nn.Module):

    def __init__(self, feat_dim: int | None = None) -> None:
        super().__init__()

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if a.shape != b.shape:
            raise ValueError(
                f"AverageFusion requires equal shapes; got {tuple(a.shape)} vs {tuple(b.shape)}"
            )
        return 0.5 * (a + b)


def build_fusion(fusion_type: str, feat_dim: int) -> nn.Module:
    if fusion_type == "concat":
        return ConcatFusion()
    if fusion_type == "gated":
        return GatedFusion(feat_dim)
    if fusion_type == "average":
        return AverageFusion(feat_dim)
    if fusion_type == "concat_proj":
        return ConcatProjFusion(feat_dim)
    raise ValueError(
        f"Unknown fusion type '{fusion_type}'. "
        "Choose: concat, gated, average, concat_proj."
    )
