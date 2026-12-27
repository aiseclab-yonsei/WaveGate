from __future__ import annotations

import torch
import torch.nn as nn

import warnings

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=UserWarning, module="pytorch_wavelets")
    from pytorch_wavelets import DWTForward


class WaveletBandExtractor(nn.Module):

    def __init__(
        self,
        embed_dim: int,
        levels: int = 2,
        wave: str = "db4",
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        if levels < 1:
            raise ValueError("levels must be >= 1")
        self.levels = levels
        self.wave = wave
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.num_bands = 1 + levels * 3

        self.dwt = DWTForward(J=levels, wave=wave, mode="zero")

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(in_channels, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(f"Expected 4D input, got shape {x.shape}")
        if x.size(1) != self.in_channels:
            raise ValueError(
                f"Input channels {x.size(1)} != configured in_channels "
                f"{self.in_channels}"
            )

        ll, hf_list = self.dwt(x)
        tokens: list[torch.Tensor] = []

        ll_pooled = self.pool(ll).flatten(1)
        tokens.append(self.proj(ll_pooled))

        for hf in hf_list:
            for orient in range(3):
                sub = hf[:, :, orient]
                sub_pooled = self.pool(sub).flatten(1)
                tokens.append(self.proj(sub_pooled))

        return torch.stack(tokens, dim=1)
