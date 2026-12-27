"""Biometric anti-spoofing evaluation metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_metrics(
    labels: np.ndarray,
    attack_probs: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """Compute a full suite of anti-spoofing metrics."""
    preds = (attack_probs >= threshold).astype(int)

    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (cm[0, 0], 0, 0, cm[1, 1])

    apcer = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    bpcer = fp / (tn + fp) if (tn + fp) > 0 else 0.0
    acer  = (apcer + bpcer) / 2.0

    try:
        auc = roc_auc_score(labels, attack_probs)
        fpr, tpr, thresholds = roc_curve(labels, attack_probs)
        fnr = 1.0 - tpr
        eer_idx = np.nanargmin(np.abs(fpr - fnr))
        eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
        roc_pts = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "thresholds": thresholds.tolist()}
    except ValueError:
        auc, eer = 0.0, 0.5
        roc_pts = {}

    return {
        "accuracy":        float(accuracy_score(labels, preds)),
        "precision":       float(precision_score(labels, preds, zero_division=0)),
        "recall":          float(recall_score(labels, preds, zero_division=0)),
        "f1":              float(f1_score(labels, preds, zero_division=0)),
        "roc_auc":         float(auc),
        "eer":             float(eer),
        "apcer":           float(apcer),
        "bpcer":           float(bpcer),
        "acer":            float(acer),
        "threshold":       float(threshold),
        "confusion_matrix": cm.tolist(),
        "roc_curve":       roc_pts,
    }
