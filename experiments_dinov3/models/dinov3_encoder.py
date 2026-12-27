"""DINOv3 ViT patch encoder."""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import torch
import torch.nn as nn


_NATIVE_DIMS = {
    "vits16": 384,
    "vitb16": 768,
    "vitl16": 1024,
    "vith16plus": 1280,
    "vit7b16": 4096,
}

_BACKBONE_FACTORY = {
    "vits16": "vit_small",
    "vitb16": "vit_base",
    "vitl16": "vit_large",
    "vith16plus": "vit_huge2",
    "vit7b16": "vit_7b",
}

_PATCH_KEYS = ("x_norm_patchtokens", "x_norm_patch_tokens", "patch_tokens", "last_hidden_state")
_CLS_KEYS   = ("x_norm_clstoken", "x_norm_cls_token", "cls_token", "pooler_output")


class _TinyViTStandin(nn.Module):
    """A minimal ViT-like module for INTERFACE/shape unit tests only."""

    def __init__(self, native_dim: int, patch_size: int = 16, img_size: int = 224):
        super().__init__()
        self.patch_size = patch_size
        self.grid = img_size // patch_size
        self.n_patches = self.grid * self.grid
        self.native_dim = native_dim
        self.proj = nn.Conv2d(3, native_dim, kernel_size=patch_size, stride=patch_size)
        self.cls = nn.Parameter(torch.zeros(1, native_dim))

    def forward_features(self, x: torch.Tensor) -> dict:
        feat = self.proj(x)
        b, d, h, w = feat.shape
        patches = feat.flatten(2).transpose(1, 2)
        cls = self.cls.expand(b, -1)
        return {"x_norm_patchtokens": patches, "x_norm_clstoken": cls}


class DINOv3PatchEncoder(nn.Module):
    """DINOv3 ViT patch encoder with optional fine-tuning."""

    def __init__(
        self,
        embed_dim: int = 384,
        freeze: bool = True,
        variant: str = "vits16",
        hub_repo: str = "facebookresearch/dinov3",
        weights_path: str | None = None,
        allow_random_init: bool = False,
        hf_id: str | None = None,
        num_register_tokens: int = 4,
        lora: dict | None = None,
    ) -> None:
        super().__init__()
        if variant not in _NATIVE_DIMS:
            raise ValueError(
                f"Unknown DINOv3 variant '{variant}'. "
                f"Choose from: {list(_NATIVE_DIMS)}"
            )
        self.variant = variant
        self.native_dim = _NATIVE_DIMS[variant]
        self.embed_dim = embed_dim
        self.freeze = freeze
        self._is_standin = False
        self._backend = "native"
        self._num_register = int(num_register_tokens)
        self._hf_id = hf_id or os.environ.get(
            "DINOV3_HF_ID", f"facebook/dinov3-{variant}-pretrain-lvd1689m",
        )

        self.dino = self._load_backbone(
            variant, hub_repo, weights_path, allow_random_init,
        )

        reported = getattr(self.dino, "embed_dim", None)
        if isinstance(reported, int) and reported != self.native_dim:
            warnings.warn(
                f"DINOv3 {variant} reports embed_dim={reported}, "
                f"table said {self.native_dim}; using reported value.",
                stacklevel=2,
            )
            self.native_dim = reported

        if freeze:
            for p in self.dino.parameters():
                p.requires_grad = False
            self.dino.eval()

        self._lora_enabled = False
        if lora:
            if not freeze:
                raise ValueError("LoRA requires freeze=True (adapters over a "
                                 "frozen backbone). Set freeze_dino=true.")
            self._apply_lora(lora)

        if self.native_dim == embed_dim:
            self.proj_patch = nn.Identity()
            self.proj_cls = nn.Identity()
        else:
            self.proj_patch = nn.Linear(self.native_dim, embed_dim)
            self.proj_cls = nn.Sequential(
                nn.Linear(self.native_dim, embed_dim),
                nn.ReLU(inplace=True),
            )

    def _load_backbone(self, variant, hub_repo, weights_path, allow_random_init):
        """Load DINOv3 backbone, most-reliable path first."""
        errors: list[str] = []
        factory_name = _BACKBONE_FACTORY.get(variant, "vit_small")

        try:
            from transformers import AutoModel
            model = AutoModel.from_pretrained(self._hf_id)
            self._backend = "hf"
            n_reg = getattr(getattr(model, "config", None), "num_register_tokens", None)
            if isinstance(n_reg, int):
                self._num_register = n_reg
            return model
        except Exception as exc:
            errors.append(f"transformers.AutoModel({self._hf_id}): {exc}")

        try:
            model = self._load_via_direct_import(
                variant, hub_repo, factory_name, weights_path,
            )
            if model is not None:
                self._backend = "native"
                return model
        except Exception as exc:
            errors.append(f"direct-import({factory_name}): {exc}")

        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                model = torch.hub.load(
                    hub_repo, f"dinov3_{variant}", source="github", verbose=False,
                )
            if weights_path:
                self._load_weights_into(model, weights_path)
            self._backend = "native"
            return model
        except Exception as exc:
            errors.append(f"torch.hub({hub_repo}, dinov3_{variant}): {exc}")

        if allow_random_init:
            warnings.warn(
                "DINOv3 real weights unavailable; building a RANDOM-INIT "
                "stand-in ViT for interface tests. DO NOT train or report.",
                stacklevel=2,
            )
            self._is_standin = True
            self._backend = "standin"
            return _TinyViTStandin(self.native_dim)

        raise RuntimeError(
            "Failed to load DINOv3 through any path.\n  " + "\n  ".join(errors)
            + "\nOffline: prefetch on a login node, or pass weights_path / "
              "set DINOV3_HF_ID, or use allow_random_init=True for tests only."
        )

    def _load_via_direct_import(self, variant, hub_repo, factory_name, weights_path):
        import importlib
        import sys as _sys

        repo_dir = torch.hub.get_dir() + f"/{hub_repo.replace('/', '_')}_main"
        if not Path(repo_dir).exists():
            try:
                torch.hub.load(hub_repo, "dinov3_" + variant, source="github",
                               verbose=False, trust_repo=True)
            except Exception:
                pass

        if not Path(repo_dir).exists():
            raise FileNotFoundError(f"DINOv3 repo dir not found: {repo_dir}")

        if repo_dir not in _sys.path:
            _sys.path.insert(0, repo_dir)
        vt = importlib.import_module("dinov3.models.vision_transformer")
        factory = getattr(vt, factory_name)
        model = factory(patch_size=16, img_size=224)

        wp = weights_path or os.environ.get("DINOV3_WEIGHTS", "")
        if wp:
            self._load_weights_into(model, wp)
        else:
            warnings.warn(
                f"DINOv3 {variant} backbone constructed WITHOUT pretrained "
                f"weights (no weights_path / DINOV3_WEIGHTS). Fine for interface "
                f"checks; provide real weights before training/reporting.",
                stacklevel=2,
            )
        return model

    @staticmethod
    def _load_weights_into(model: nn.Module, weights_path: str) -> None:
        p = Path(weights_path)
        if not p.exists():
            raise FileNotFoundError(f"DINOv3 weights_path not found: {p}")
        state = torch.load(str(p), map_location="cpu")
        state = state.get("model", state) if isinstance(state, dict) else state
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            warnings.warn(
                f"DINOv3 weights non-strict load: missing={len(missing)} "
                f"unexpected={len(unexpected)}", stacklevel=2,
            )

    def _apply_lora(self, lora: dict) -> None:
        """Wrap the frozen DINOv3 backbone with LoRA adapters via `peft`."""
        try:
            from peft import LoraConfig, get_peft_model
        except Exception as exc:
            raise RuntimeError(
                "LoRA requested but `peft` is not installed. "
                "pip install peft."
            ) from exc

        targets = lora.get("target_modules") or ["q_proj", "v_proj"]
        cfg = LoraConfig(
            r=int(lora.get("r", 8)),
            lora_alpha=int(lora.get("alpha", 16)),
            lora_dropout=float(lora.get("dropout", 0.05)),
            target_modules=list(targets),
            bias="none",
        )
        self.dino = get_peft_model(self.dino, cfg)
        self._lora_enabled = True
        n_tr = sum(p.numel() for p in self.dino.parameters() if p.requires_grad)
        if n_tr == 0:
            warnings.warn(
                "LoRA applied but no trainable params - check target_modules "
                f"match the model. Given: {targets}", stacklevel=2,
            )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze and not self._lora_enabled:
            self.dino.eval()
        return self

    @staticmethod
    def _extract(features) -> tuple[torch.Tensor, torch.Tensor]:
        """Pull (patch_tokens, cls_token) from a variety of output shapes."""
        if isinstance(features, dict):
            patch = next((features[k] for k in _PATCH_KEYS if k in features), None)
            cls   = next((features[k] for k in _CLS_KEYS   if k in features), None)
            if patch is None:
                raise KeyError(
                    f"DINOv3 forward_features returned dict without a known "
                    f"patch-token key. Keys: {list(features.keys())}"
                )
            if cls is None:
                if patch.dim() == 3:
                    cls = patch[:, 0, :]
                    patch = patch[:, 1:, :]
                else:
                    raise KeyError(
                        f"DINOv3 output missing a CLS-token key. Keys: {list(features.keys())}"
                    )
            return patch, cls
        raise TypeError(
            f"Unexpected DINOv3 forward_features return type: {type(features)}"
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return patch tokens + projected CLS + a 2D spatial map."""
        if x.dim() != 4 or x.size(1) != 3:
            raise ValueError(f"Expected (B, 3, H, W) input, got {tuple(x.shape)}")

        def _run():
            if self._backend == "hf":
                outputs = self.dino(x)
                lhs = outputs.last_hidden_state
                cls = lhs[:, 0, :]
                patch = lhs[:, 1 + self._num_register:, :]
                return patch, cls
            features = self.dino.forward_features(x)
            return self._extract(features)

        if self.freeze and not self._lora_enabled:
            with torch.no_grad():
                patch_tokens, cls_token = _run()
        else:
            patch_tokens, cls_token = _run()

        patches = self.proj_patch(patch_tokens)
        glob = self.proj_cls(cls_token)

        b, n, d = patches.shape
        side = int(n ** 0.5)
        spatial_map = (
            patches.transpose(1, 2).reshape(b, d, side, side)
            if side * side == n else None
        )

        out = {"patches": patches, "global": glob}
        if spatial_map is not None:
            out["spatial_map"] = spatial_map
        return out
