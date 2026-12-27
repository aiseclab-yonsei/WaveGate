from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from src.models.external.npr import NPR
from src.models.fusion import build_fusion
from src.models.heads import BinaryHead, MultiClassHead
from src.models.hybrid_wavelet_dino import HybridWaveletDino
from src.utils.config import DotDict
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _strip_prefix(state_dict: dict, prefix: str) -> dict:
    """Return state_dict with `prefix` removed from each key, when present."""
    out = {}
    for k, v in state_dict.items():
        if k.startswith(prefix):
            out[k[len(prefix):]] = v
        else:
            out[k] = v
    return out


def _load_backbone_ckpt(model: nn.Module, ckpt_path: str | Path, label: str) -> None:
    """Load a checkpoint into ``model``. Tolerates wrappers like."""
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
            "[%s] non-strict load: missing=%d unexpected=%d  "
            "(first missing: %s; first unexpected: %s)",
            label, len(missing), len(unexpected),
            missing[:1], unexpected[:1],
        )
    else:
        logger.info("[%s] checkpoint loaded cleanly from %s", label, p)


def _freeze(module: nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad = False
    module.eval()


class HybridWaveDinoNPR(nn.Module):
    """Feature-level late fusion of frozen WaveDINO-ft and frozen NPR."""

    NPR_FEAT_DIM = 2048

    def __init__(self, cfg: DotDict) -> None:
        super().__init__()

        self.expert_mode = str(getattr(cfg, "expert_mode", "both"))
        if self.expert_mode not in ("both", "wd_only", "npr_only"):
            raise ValueError(
                f"expert_mode must be both|wd_only|npr_only, got '{self.expert_mode}'"
            )
        self.wd_feature_source = str(getattr(cfg, "wd_feature_source", "fused"))
        if self.wd_feature_source not in ("fused", "dino_global"):
            raise ValueError(
                f"wd_feature_source must be fused|dino_global, "
                f"got '{self.wd_feature_source}'"
            )

        need_wd  = self.expert_mode in ("both", "wd_only")
        need_npr = self.expert_mode in ("both", "npr_only")

        proj_dim    = int(getattr(cfg, "proj_dim", 512))
        fusion_type = str(getattr(cfg, "fusion", "gated"))
        if fusion_type not in ("gated", "average", "concat_proj"):
            raise ValueError(
                "HybridWaveDinoNPR supports fusion in "
                f"{{'gated','average','concat_proj'}}, got '{fusion_type}'"
            )
        dropout = float(getattr(cfg, "dropout", 0.3))

        self.wd:  nn.Module | None = None
        self.npr: nn.Module | None = None
        self.proj_wd:  nn.Module | None = None
        self.proj_npr: nn.Module | None = None
        wd_dim = 0

        if need_wd:
            wd_cfg_raw = getattr(cfg, "wd_cfg", None)
            wd_ckpt = getattr(cfg, "wd_ckpt", None)
            if wd_cfg_raw is None or not wd_ckpt:
                raise ValueError(
                    f"expert_mode='{self.expert_mode}' requires cfg.wd_cfg and "
                    "cfg.wd_ckpt (WaveDINO expert)."
                )
            wd_cfg = wd_cfg_raw if isinstance(wd_cfg_raw, DotDict) else DotDict(dict(wd_cfg_raw))
            self.wd = HybridWaveletDino(wd_cfg)
            _load_backbone_ckpt(self.wd, wd_ckpt, label="WaveDINO-ft")
            _freeze(self.wd)
            embed_dim = int(getattr(wd_cfg, "embed_dim", 384))
            wd_dim = embed_dim * 2 if self.wd_feature_source == "fused" else embed_dim
            self.proj_wd = nn.Linear(wd_dim, proj_dim)

        if need_npr:
            npr_cfg_raw = getattr(cfg, "npr_cfg", None)
            npr_ckpt = getattr(cfg, "npr_ckpt", None)
            if npr_cfg_raw is None or not npr_ckpt:
                raise ValueError(
                    f"expert_mode='{self.expert_mode}' requires cfg.npr_cfg and "
                    "cfg.npr_ckpt (NPR expert)."
                )
            npr_cfg = npr_cfg_raw if isinstance(npr_cfg_raw, DotDict) else DotDict(dict(npr_cfg_raw))
            self.npr = NPR(npr_cfg)
            _load_backbone_ckpt(self.npr, npr_ckpt, label="NPR")
            _freeze(self.npr)
            self.proj_npr = nn.Linear(self.NPR_FEAT_DIM, proj_dim)

        self.fusion: nn.Module | None = None
        if self.expert_mode == "both":
            self.fusion = build_fusion(fusion_type, proj_dim)
        self.fusion_type = fusion_type
        self.proj_dim = proj_dim
        self.wd_feat_dim = wd_dim

        self.binary_head = BinaryHead(proj_dim, dropout)

        self.domain_head: nn.Module | None = None
        if bool(getattr(cfg, "use_domain_head", False)):
            self.domain_head = MultiClassHead(proj_dim, 3, dropout)

        self.attack_type_head: nn.Module | None = None
        if bool(getattr(cfg, "use_attack_type_head", False)):
            n_attack = int(getattr(cfg, "num_attack_types", 8))
            self.attack_type_head = MultiClassHead(proj_dim, n_attack, dropout)

    def train(self, mode: bool = True):
        """Override so backbones stay in eval mode even when parent is train()."""
        super().train(mode)
        if self.wd is not None:
            self.wd.eval()
        if self.npr is not None:
            self.npr.eval()
        return self

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        import contextlib
        ctx = contextlib.nullcontext() if torch.is_grad_enabled() else torch.no_grad()

        wd_out: dict | None = None
        npr_out: dict | None = None
        with ctx:
            if self.wd is not None:
                wd_out = self.wd(batch)
            if self.npr is not None:
                npr_out = self.npr(batch)

        z_wd = z_npr = None
        if wd_out is not None:
            wd_feat = (wd_out["features"] if self.wd_feature_source == "fused"
                       else wd_out["rgb_features"])
            z_wd = self.proj_wd(wd_feat)
        if npr_out is not None:
            npr_feat = npr_out["features"]
            z_npr = self.proj_npr(npr_feat)

        if self.expert_mode == "wd_only":
            fused = z_wd
        elif self.expert_mode == "npr_only":
            fused = z_npr
        else:
            fused = self.fusion(z_wd, z_npr)

        out: dict[str, torch.Tensor] = {
            "logits":   self.binary_head(fused),
            "features": fused,
        }
        if wd_out is not None:
            out["wd_features"] = wd_out["features"]
        if npr_out is not None:
            out["npr_features"] = npr_out["features"]
        gate_mean = getattr(self.fusion, "last_gate_mean", None) if self.fusion is not None else None
        if gate_mean is not None:
            out["gate_weight_wd"] = gate_mean
        if wd_out is not None and "logits" in wd_out:
            out["wd_logits"] = wd_out["logits"]
        if npr_out is not None and "logits" in npr_out:
            out["npr_logits"] = npr_out["logits"]
        if self.domain_head is not None:
            out["domain_logits"] = self.domain_head(fused)
        if self.attack_type_head is not None:
            out["attack_type_logits"] = self.attack_type_head(fused)
        return out
