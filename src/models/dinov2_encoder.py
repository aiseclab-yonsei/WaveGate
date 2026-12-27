"""DINOv2 ViT-S patch encoder."""
from __future__ import annotations

import warnings

import torch
import torch.nn as nn


class _DINOv2PatchEncoder(nn.Module):
    """DINOv2 ViT-S/14 patch encoder with optional fine-tuning."""

    NATIVE_DIMS = {
        "vits14": 384,
        "vitb14": 768,
        "vitl14": 1024,
        "vitg14": 1536,
    }

    def __init__(
        self,
        embed_dim: int = 384,
        freeze: bool = True,
        variant: str = "vits14",
    ) -> None:
        super().__init__()
        if variant not in self.NATIVE_DIMS:
            raise ValueError(
                f"Unknown DINOv2 variant '{variant}'. "
                f"Choose from: {list(self.NATIVE_DIMS)}"
            )
        self.variant = variant
        self.native_dim = self.NATIVE_DIMS[variant]
        self.embed_dim = embed_dim
        self.freeze = freeze

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            self.dino = torch.hub.load(
                "facebookresearch/dinov2", f"dinov2_{variant}",
                source="github", verbose=False,
            )

        if freeze:
            for p in self.dino.parameters():
                p.requires_grad = False
            self.dino.eval()

        if self.native_dim == embed_dim:
            self.proj_patch = nn.Identity()
            self.proj_cls = nn.Identity()
        else:
            self.proj_patch = nn.Linear(self.native_dim, embed_dim)
            self.proj_cls = nn.Sequential(
                nn.Linear(self.native_dim, embed_dim),
                nn.ReLU(inplace=True),
            )

    def train(self, mode: bool = True):
        """Override train() to keep DINOv2 in eval mode if frozen."""
        super().train(mode)
        if self.freeze:
            self.dino.eval()
        return self

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Extract patch tokens and [CLS] global feature."""
        if x.dim() != 4 or x.size(1) != 3:
            raise ValueError(
                f"Expected (B, 3, H, W) input, got shape {x.shape}"
            )

        if self.freeze:
            with torch.no_grad():
                features = self.dino.forward_features(x)
        else:
            features = self.dino.forward_features(x)

        patch_tokens = features["x_norm_patchtokens"]
        cls_token = features["x_norm_clstoken"]

        patches = self.proj_patch(patch_tokens)
        glob = self.proj_cls(cls_token)

        b, n, d = patches.shape
        side = int(n ** 0.5)
        if side * side != n:
            spatial_map = None
        else:
            spatial_map = patches.transpose(1, 2).reshape(b, d, side, side)

        out = {"patches": patches, "global": glob}
        if spatial_map is not None:
            out["spatial_map"] = spatial_map
        return out
