"""FFT image generation from RGB face crops."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def compute_fft_image(rgb_path: str | Path, output_size: int = 224) -> np.ndarray:
    """Compute a log-magnitude FFT spectrum image from an RGB file."""
    img = Image.open(rgb_path).convert("L").resize((output_size, output_size))
    gray = np.array(img, dtype=np.float32)

    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    magnitude = np.log1p(np.abs(spectrum))

    lo, hi = magnitude.min(), magnitude.max()
    if hi > lo:
        normalized = ((magnitude - lo) / (hi - lo) * 255).astype(np.uint8)
    else:
        normalized = np.zeros_like(magnitude, dtype=np.uint8)

    fft_3ch = np.stack([normalized] * 3, axis=-1)
    return fft_3ch


def save_fft_image(rgb_path: str | Path, fft_path: str | Path, output_size: int = 224) -> Path:
    """Compute and save an FFT image."""
    arr = compute_fft_image(rgb_path, output_size)
    p = Path(fft_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, "RGB").save(p)
    return p
