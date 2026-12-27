"""Threshold selection from validation set."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_curve


def select_threshold(
    labels: np.ndarray,
    attack_probs: np.ndarray,
    method: str = "val_eer",
    fixed_value: float = 0.5,
) -> tuple[float, str]:
    """Select a decision threshold from validation set predictions."""
    if method == "fixed":
        return float(fixed_value), "fixed"

    fpr, tpr, thresholds = roc_curve(labels, attack_probs)
    fnr = 1.0 - tpr

    if method == "val_eer":
        idx = np.nanargmin(np.abs(fpr - fnr))
        return float(thresholds[idx]), "val_eer"

    if method == "val_min_acer":
        bpcer = fpr
        apcer = fnr
        acer  = (apcer + bpcer) / 2.0
        idx   = np.argmin(acer)
        return float(thresholds[idx]), "val_min_acer"

    raise ValueError(
        f"Unknown threshold method '{method}'. "
        "Choose: val_eer, val_min_acer, fixed."
    )
