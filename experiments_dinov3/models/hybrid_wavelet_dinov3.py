from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.models.freq_alignment import FrequencyAlignment
from src.models.freq_mvs import FrequencyMVS
from src.models.heads import BinaryHead, MultiClassHead
from src.models.wavelet_band_extractor import WaveletBandExtractor
from src.utils.config import DotDict

from models.dinov3_encoder import DINOv3PatchEncoder


class HybridWaveletDINOv3(nn.Module):
    """Path-D-style expert with a DINOv3 backbone."""

    def __init__(self, cfg: DotDict) -> None:
        super().__init__()
        embed_dim      = int(getattr(cfg, "embed_dim", 384))
        dropout        = float(getattr(cfg, "dropout", 0.3))
        num_mvs_iters  = int(getattr(cfg, "num_mvs_iters", 3))
        wavelet_levels = int(getattr(cfg, "wavelet_levels", 2))
        wavelet_type   = str(getattr(cfg, "wavelet_type", "db4"))
        align_alpha    = float(getattr(cfg, "align_alpha", 10.0))
        freeze_dino    = bool(getattr(cfg, "freeze_dino", True))

        variant       = str(getattr(cfg, "dinov3_variant", "vits16"))
        hub_repo      = str(getattr(cfg, "dinov3_hub_repo", "facebookresearch/dinov3"))
        weights_path  = getattr(cfg, "dinov3_weights_path", None)
        allow_random  = bool(getattr(cfg, "allow_random_init", False))
        lora_raw      = getattr(cfg, "lora", None)
        lora = dict(lora_raw) if lora_raw else None

        self.embed_dim = embed_dim

        self.rgb_encoder = DINOv3PatchEncoder(
            embed_dim=embed_dim, freeze=freeze_dino, variant=variant,
            hub_repo=hub_repo, weights_path=weights_path,
            allow_random_init=allow_random, lora=lora,
        )
        self.fft_encoder = DINOv3PatchEncoder(
            embed_dim=embed_dim, freeze=freeze_dino, variant=variant,
            hub_repo=hub_repo, weights_path=weights_path,
            allow_random_init=allow_random, lora=lora,
        )

        self.wavelet_extractor = WaveletBandExtractor(
            embed_dim=embed_dim, levels=wavelet_levels,
            wave=wavelet_type, in_channels=3,
        )

        self.freq_mvs   = FrequencyMVS(embed_dim, num_iters=num_mvs_iters)
        self.freq_align = FrequencyAlignment(embed_dim, alpha=align_alpha)

        fused_dim = embed_dim * 2
        self.binary_head = BinaryHead(fused_dim, dropout)
        self.aux_head    = BinaryHead(embed_dim, dropout)

        self.domain_head: nn.Module | None = None
        if bool(getattr(cfg, "use_domain_head", False)):
            self.domain_head = MultiClassHead(fused_dim, 3, dropout)

        self.attack_type_head: nn.Module | None = None
        if bool(getattr(cfg, "use_attack_type_head", False)):
            n_attack = int(getattr(cfg, "num_attack_types", 8))
            self.attack_type_head = MultiClassHead(fused_dim, n_attack, dropout)

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        rgb_out = self.rgb_encoder(batch["rgb"])
        fft_out = self.fft_encoder(batch["fft"])

        wavelet_bands = self.wavelet_extractor(batch["rgb"])

        mv = self.freq_mvs(rgb_out["patches"], wavelet_bands)
        mv_pool = mv.mean(dim=1)

        aux_pool = self.freq_align(rgb_out["patches"], wavelet_bands)

        fused = torch.cat([mv_pool, aux_pool], dim=-1)

        out: dict[str, torch.Tensor] = {
            "logits":       self.binary_head(fused),
            "aux_logits":   self.aux_head(aux_pool),
            "rgb_features": rgb_out["global"],
            "fft_features": fft_out["global"],
            "features":     fused,
        }
        if self.domain_head is not None:
            out["domain_logits"] = self.domain_head(fused)
        if self.attack_type_head is not None:
            out["attack_type_logits"] = self.attack_type_head(fused)
        return out
