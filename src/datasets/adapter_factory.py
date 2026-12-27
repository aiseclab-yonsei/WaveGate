"""Factory function to create dataset adapters from config."""

from __future__ import annotations

from src.datasets.adapters.base_adapter import BaseAdapter
from src.utils.config import DotDict

_REGISTRY: dict[str, type] = {}


def _register():
    """Lazily import adapters to avoid circular imports at module load."""
    global _REGISTRY
    if _REGISTRY:
        return
    from src.datasets.adapters.public_uad_adapter import PublicUADAdapter
    _REGISTRY = {
        "public_uad": PublicUADAdapter,
    }


def create_adapter(cfg: DotDict, dummy: bool = False) -> BaseAdapter:
    """Instantiate the correct dataset adapter from cfg.dataset.adapter_name."""
    _register()
    name = cfg.dataset.adapter_name
    if name not in _REGISTRY:
        raise ValueError(
            f"Unknown adapter_name '{name}'. "
            f"Available adapters: {sorted(_REGISTRY.keys())}. "
            "Check cfg.dataset.adapter_name in your experiment config."
        )
    cls = _REGISTRY[name]
    try:
        return cls(cfg, dummy=dummy)
    except TypeError:
        return cls(cfg)
