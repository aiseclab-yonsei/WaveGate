"""DINOv3 + NPR gated hybrid."""
from __future__ import annotations

import contextlib
import sys
from pathlib import Path

import torch
import torch.nn as nn

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.models.external.npr import NPR
from src.models.fusion import build_fusion
from src.models.heads import BinaryHead, MultiClassHead
from src.utils.config import DotDict
from src.utils.logger import get_logger

from models.hybrid_wavelet_dinov3 import HybridWaveletDINOv3

logger = get_logger(__name__)


def _load_backbone_ckpt(model: nn.Module, ckpt_path, label: str) -> None:
    p = Path(ckpt_path)
    if not p.exists():
        raise FileNotFoundError(
            f"{label} checkpoint not found at {p}. Provide a valid path via cfg."
        )
    ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        logger.warning(
            "[%s] non-strict load: missing=%d unexpected=%d (first missing: %s; "
            "first unexpected: %s)", label, len(missing), len(unexpected),
            missing[:1], unexpected[:1],
        )
    else:
        logger.info("[%s] checkpoint loaded cleanly from %s", label, p)


def _freeze(module: nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad = False
    module.eval()


class HybridDINOv3NPR(nn.Module):
    """Feature-level late fusion of a frozen WaveDINOv3 expert and frozen NPR."""

    WD_FEAT_DIM  = 768
    NPR_FEAT_DIM = 2048

    def __init__(self, cfg: DotDict) -> None:
        super().__init__()

        wd_cfg_raw  = getattr(cfg, "wd_cfg", None)
        npr_cfg_raw = getattr(cfg, "npr_cfg", None)
        if wd_cfg_raw is None or npr_cfg_raw is None:
            raise ValueError(
                "HybridDINOv3NPR requires cfg.wd_cfg AND cfg.npr_cfg."
            )
        wd_cfg  = wd_cfg_raw  if isinstance(wd_cfg_raw, DotDict)  else DotDict(dict(wd_cfg_raw))
        npr_cfg = npr_cfg_raw if isinstance(npr_cfg_raw, DotDict) else DotDict(dict(npr_cfg_raw))

        proj_dim    = int(getattr(cfg, "proj_dim", 512))
        fusion_type = str(getattr(cfg, "fusion", "gated"))
        if fusion_type not in ("gated", "average"):
            raise ValueError(
                f"fusion in {{'gated','average'}}, got '{fusion_type}'"
            )
        dropout = float(getattr(cfg, "dropout", 0.3))

        self.wd  = HybridWaveletDINOv3(wd_cfg)
        self.npr = NPR(npr_cfg)

        require_wd = bool(getattr(cfg, "require_wd_ckpt", True))
        wd_ckpt  = getattr(cfg, "wd_ckpt", None)
        npr_ckpt = getattr(cfg, "npr_ckpt", None)

        if wd_ckpt:
            _load_backbone_ckpt(self.wd, wd_ckpt, label="WaveDINOv3")
        elif require_wd:
            raise ValueError(
                "HybridDINOv3NPR requires cfg.wd_ckpt (trained WaveDINOv3 expert). "
                "Set require_wd_ckpt=False to use the frozen-backbone init instead."
            )
        else:
            logger.warning("No wd_ckpt given; WaveDINOv3 expert uses frozen-backbone init.")

        if not npr_ckpt:
            raise ValueError("HybridDINOv3NPR requires cfg.npr_ckpt (trained NPR).")
        _load_backbone_ckpt(self.npr, npr_ckpt, label="NPR")

        _freeze(self.wd)
        _freeze(self.npr)

        self.proj_wd  = nn.Linear(self.WD_FEAT_DIM,  proj_dim)
        self.proj_npr = nn.Linear(self.NPR_FEAT_DIM, proj_dim)
        self.fusion = build_fusion(fusion_type, proj_dim)
        self.fusion_type = fusion_type
        self.proj_dim = proj_dim
        self.binary_head = BinaryHead(proj_dim, dropout)

        self.domain_head: nn.Module | None = None
        if bool(getattr(cfg, "use_domain_head", False)):
            self.domain_head = MultiClassHead(proj_dim, 3, dropout)

        self.attack_type_head: nn.Module | None = None
        if bool(getattr(cfg, "use_attack_type_head", False)):
            n_attack = int(getattr(cfg, "num_attack_types", 8))
            self.attack_type_head = MultiClassHead(proj_dim, n_attack, dropout)

    def train(self, mode: bool = True):
        super().train(mode)
        self.wd.eval()
        self.npr.eval()
        return self

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        ctx = contextlib.nullcontext() if torch.is_grad_enabled() else torch.no_grad()
        with ctx:
            wd_out  = self.wd(batch)
            npr_out = self.npr(batch)
        wd_feat  = wd_out["features"]
        npr_feat = npr_out["features"]

        z_wd  = self.proj_wd(wd_feat)
        z_npr = self.proj_npr(npr_feat)
        fused = self.fusion(z_wd, z_npr)

        out: dict[str, torch.Tensor] = {
            "logits":       self.binary_head(fused),
            "features":     fused,
            "wd_features":  wd_feat,
            "npr_features": npr_feat,
        }
        gate_mean = getattr(self.fusion, "last_gate_mean", None)
        if gate_mean is not None:
            out["gate_weight_wd"] = gate_mean
        if "logits" in wd_out:
            out["wd_logits"] = wd_out["logits"]
        if "logits" in npr_out:
            out["npr_logits"] = npr_out["logits"]
        if self.domain_head is not None:
            out["domain_logits"] = self.domain_head(fused)
        if self.attack_type_head is not None:
            out["attack_type_logits"] = self.attack_type_head(fused)
        return out
