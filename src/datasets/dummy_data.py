"""Dummy image generators for smoke testing without real datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def make_dummy_rgb(path: str | Path, size: tuple[int, int] = (224, 224)) -> Path:
    """Create a random RGB JPEG image."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.random.randint(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr, "RGB").save(p)
    return p


def make_dummy_fft(path: str | Path, size: tuple[int, int] = (224, 224)) -> Path:
    """Create a synthetic FFT-like image (centered bright spot, dark surround)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    y, x = np.ogrid[:h, :w]
    cy, cx = h // 2, w // 2
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    spectrum = np.clip(255 * np.exp(-dist / (w * 0.15)), 0, 255).astype(np.uint8)
    arr = np.stack([spectrum] * 3, axis=-1)
    Image.fromarray(arr, "RGB").save(p)
    return p
