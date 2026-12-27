from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tvm

from src.models.freq_alignment import FrequencyAlignment
from src.models.freq_band_extractor import FrequencyBandExtractor
from src.models.freq_mvs import FrequencyMVS
from src.models.heads import BinaryHead, MultiClassHead
from src.utils.config import DotDict


class _ResNetPatchEncoder(nn.Module):
    """ResNet18-based encoder that exposes both pooled embedding and patch tokens."""

    def __init__(
        self,
        backbone_name: str,
        pretrained: bool,
        embed_dim: int,
    ) -> None:
        super().__init__()
        weights = "IMAGENET1K_V1" if pretrained else None
        bb = getattr(tvm, backbone_name)(weights=weights)

        self.stem = nn.Sequential(bb.conv1, bb.bn1, bb.relu, bb.maxpool)
        self.layer1 = bb.layer1
        self.layer2 = bb.layer2
        self.layer3 = bb.layer3
        self.layer4 = bb.layer4
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.layer4_channels = bb.fc.in_features

        self.patch_proj = nn.Conv2d(self.layer4_channels, embed_dim, kernel_size=1, bias=False)
        self.global_proj = nn.Sequential(
            nn.Linear(self.layer4_channels, embed_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return both patch tokens and pooled global embedding."""
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        feat = self.layer4(x)

        patches = self.patch_proj(feat)
        patches = patches.flatten(2).transpose(1, 2)

        pooled = self.avgpool(feat).flatten(1)
        glob = self.global_proj(pooled)

        return {"patches": patches, "spatial_map": feat, "global": glob}


class HybridFreqMVS(nn.Module):
    """RGB+FFT hybrid with Frequency-Band Multi-View Slot Attention."""

    def __init__(self, cfg: DotDict) -> None:
        super().__init__()
        backbone_name = getattr(cfg, "backbone", "resnet18")
        pretrained    = getattr(cfg, "pretrained", True)
        embed_dim     = getattr(cfg, "embed_dim", 256)
        dropout       = getattr(cfg, "dropout", 0.3)
        num_mvs_iters = int(getattr(cfg, "num_mvs_iters", 3))
        low_thresh    = float(getattr(cfg, "freq_low_thresh", 0.33))
        high_thresh   = float(getattr(cfg, "freq_high_thresh", 0.66))
        align_alpha   = float(getattr(cfg, "align_alpha", 10.0))

        self.rgb_encoder = _ResNetPatchEncoder(backbone_name, pretrained, embed_dim)
        self.fft_encoder = _ResNetPatchEncoder(backbone_name, pretrained, embed_dim)

        self.band_extractor = FrequencyBandExtractor(embed_dim, low_thresh, high_thresh)
        self.fft_to_embed = nn.Conv2d(
            self.fft_encoder.layer4_channels, embed_dim, kernel_size=1, bias=False,
        )

        self.freq_mvs = FrequencyMVS(embed_dim, num_iters=num_mvs_iters)
        self.freq_align = FrequencyAlignment(embed_dim, alpha=align_alpha)

        fused_dim = embed_dim * 2
        self.binary_head = BinaryHead(fused_dim, dropout)
        self.aux_head    = BinaryHead(embed_dim, dropout)

        self.domain_head: nn.Module | None = None
        if getattr(cfg, "use_domain_head", False):
            self.domain_head = MultiClassHead(fused_dim, 3, dropout)

        self.attack_type_head: nn.Module | None = None
        if getattr(cfg, "use_attack_type_head", False):
            n_attack = getattr(cfg, "num_attack_types", 8)
            self.attack_type_head = MultiClassHead(fused_dim, n_attack, dropout)

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        """Forward pass."""
        rgb = self.rgb_encoder(batch["rgb"])
        fft = self.fft_encoder(batch["fft"])

        fft_proj = self.fft_to_embed(fft["spatial_map"])
        bands = self.band_extractor(fft_proj)

        mv = self.freq_mvs(rgb["patches"], bands)
        mv_pool = mv.mean(dim=1)

        aux_pool = self.freq_align(rgb["patches"], bands)

        fused = torch.cat([mv_pool, aux_pool], dim=-1)

        out: dict[str, torch.Tensor] = {
            "logits":       self.binary_head(fused),
            "aux_logits":   self.aux_head(aux_pool),
            "rgb_features": rgb["global"],
            "fft_features": fft["global"],
            "features":     fused,
        }
        if self.domain_head is not None:
            out["domain_logits"] = self.domain_head(fused)
        if self.attack_type_head is not None:
            out["attack_type_logits"] = self.attack_type_head(fused)
        return out
