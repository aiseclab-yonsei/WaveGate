from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrequencyMVS(nn.Module):

    def __init__(self, dim: int, num_iters: int = 3, eps: float = 1e-8) -> None:
        super().__init__()
        if num_iters < 1:
            raise ValueError("num_iters must be >= 1")
        self.dim = dim
        self.num_iters = num_iters
        self.eps = eps

        self.norm_q  = nn.LayerNorm(dim)
        self.linear_q = nn.Linear(dim, dim, bias=False)
        self.linear_k = nn.Linear(dim, dim, bias=False)
        self.linear_v = nn.Linear(dim, dim, bias=False)

        self.gru = nn.GRUCell(dim, dim)
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.ReLU(inplace=True),
            nn.Linear(dim * 2, dim),
        )

    def forward(
        self,
        patch_query: torch.Tensor,
        band_kv: torch.Tensor,
    ) -> torch.Tensor:
        if patch_query.dim() != 3 or band_kv.dim() != 3:
            raise ValueError(
                f"Expected 3D tensors, got query={patch_query.shape} kv={band_kv.shape}"
            )
        b, l, d = patch_query.shape
        if d != self.dim:
            raise ValueError(f"Feature dim mismatch: expected {self.dim}, got {d}")
        if band_kv.size(0) != b or band_kv.size(2) != d:
            raise ValueError(
                f"band_kv shape {band_kv.shape} incompatible with query {patch_query.shape}"
            )

        scale = self.dim ** -0.5
        k = self.linear_k(band_kv)
        v = self.linear_v(band_kv)

        sq = patch_query
        attn_trace: list[list[float]] = []
        for _ in range(self.num_iters):
            q = self.linear_q(self.norm_q(sq))
            attn = torch.einsum("bld,bmd->blm", q, k) * scale
            attn = F.softmax(attn, dim=1)
            attn = attn / (attn.sum(dim=2, keepdim=True) + self.eps)

            with torch.no_grad():
                attn_trace.append(attn.mean(dim=(0, 1)).tolist())

            updates = torch.einsum("blm,bmd->bld", attn, v)
            sq = self.gru(updates.reshape(-1, d), sq.reshape(-1, d)).reshape(b, l, d)
            sq = sq + self.mlp(sq)

        self.last_attn_trace = attn_trace
        return sq
