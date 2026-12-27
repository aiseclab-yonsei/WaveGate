"""NPR (Tan et al., CVPR 2024), adapted from the published method.

https://github.com/chuangchuangtan/NPR-DeepfakeDetection
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from src.models.heads import BinaryHead, MultiClassHead
from src.utils.config import DotDict


class NPRExtractor(nn.Module):
    """Neighboring Pixel Relation feature extractor."""

    def __init__(self, num_directions: int = 4) -> None:
        super().__init__()
        if num_directions not in (4, 8):
            raise ValueError("num_directions must be 4 (cardinal) or 8 (cardinal+diagonal)")
        self.num_directions = num_directions

        if num_directions == 4:
            self.shifts = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        else:
            self.shifts = [
                (-1, 0), (1, 0), (0, -1), (0, 1),
                (-1, -1), (-1, 1), (1, -1), (1, 1),
            ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:."""
        diffs = []
        for dy, dx in self.shifts:
            shifted = torch.roll(x, shifts=(dy, dx), dims=(2, 3))
            mask = torch.ones_like(x)
            if dy > 0:
                mask[:, :, :dy, :] = 0
            elif dy < 0:
                mask[:, :, dy:, :] = 0
            if dx > 0:
                mask[:, :, :, :dx] = 0
            elif dx < 0:
                mask[:, :, :, dx:] = 0
            shifted = shifted * mask
            diffs.append(x - shifted)
        return torch.cat(diffs, dim=1)


class NPR(nn.Module):
    """NPR-based deepfake detector adapted for unified attack detection."""

    def __init__(self, cfg: DotDict) -> None:
        super().__init__()
        num_dir = int(getattr(cfg, "num_directions", 4))
        dropout = float(getattr(cfg, "dropout", 0.3))
        pretrained = bool(getattr(cfg, "pretrained", True))
        backbone_name = str(getattr(cfg, "backbone", "resnet50"))

        self.npr = NPRExtractor(num_directions=num_dir)
        in_channels = 3 + 3 * num_dir
        self.channel_reduce = nn.Conv2d(in_channels, 3, kernel_size=1, bias=False)

        weights = "IMAGENET1K_V1" if pretrained else None
        if backbone_name == "resnet50":
            backbone = tvm.resnet50(weights=weights)
        elif backbone_name == "resnet18":
            backbone = tvm.resnet18(weights=weights)
        else:
            backbone = getattr(tvm, backbone_name)(weights=weights)
        feat_dim = backbone.fc.in_features
        self.backbone_features = nn.Sequential(*list(backbone.children())[:-1])

        self.binary_head = BinaryHead(feat_dim, dropout)

        self.domain_head: nn.Module | None = None
        if bool(getattr(cfg, "use_domain_head", False)):
            self.domain_head = MultiClassHead(feat_dim, 3, dropout)

        self.attack_type_head: nn.Module | None = None
        if bool(getattr(cfg, "use_attack_type_head", False)):
            n_attack = int(getattr(cfg, "num_attack_types", 8))
            self.attack_type_head = MultiClassHead(feat_dim, n_attack, dropout)

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        x = batch["rgb"]
        npr_feat = self.npr(x)
        x_aug = torch.cat([x, npr_feat], dim=1)
        x_aug = self.channel_reduce(x_aug)
        feat = self.backbone_features(x_aug)
        feat = feat.flatten(1)

        out: dict[str, torch.Tensor] = {
            "logits": self.binary_head(feat),
            "features": feat,
        }
        if self.domain_head is not None:
            out["domain_logits"] = self.domain_head(feat)
        if self.attack_type_head is not None:
            out["attack_type_logits"] = self.attack_type_head(feat)
        return out
