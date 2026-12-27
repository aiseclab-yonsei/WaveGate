"""Model factory: create models from config."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.utils.config import DotDict


def build_model(cfg: DotDict) -> nn.Module:
    """Instantiate the model specified by cfg.model.name."""
    model_cfg = cfg.model
    name: str = model_cfg.name

    if name == "freq_mvs_hybrid":
        from src.models.hybrid_freq_mvs import HybridFreqMVS
        return HybridFreqMVS(model_cfg)
    if name == "wavelet_dino_hybrid":
        from src.models.hybrid_wavelet_dino import HybridWaveletDino
        return HybridWaveletDino(model_cfg)

    if name == "npr":
        from src.models.external.npr import NPR
        return NPR(model_cfg)
    if name == "wavedino_npr_hybrid":
        from src.models.hybrid_wavedino_npr import HybridWaveDinoNPR
        return HybridWaveDinoNPR(model_cfg)

    raise ValueError(
        f"Unknown model name '{name}'. "
        "Available: freq_mvs_hybrid, wavelet_dino_hybrid, npr, wavedino_npr_hybrid. "
        "Check cfg.model.name in your experiment config."
    )


def load_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    device: str = "cpu",
) -> dict:
    """Load a saved checkpoint into a model."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state, strict=True)
    return ckpt
