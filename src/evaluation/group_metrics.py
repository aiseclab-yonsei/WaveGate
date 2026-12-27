"""Per-group (dataset, domain, attack family) evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_metrics


def compute_group_metrics(
    preds_df: pd.DataFrame,
    group_keys: list[str],
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Compute metrics for each group defined by group_keys."""
    rows = []
    valid_keys = [k for k in group_keys if k in preds_df.columns]

    for group_vals, group_df in preds_df.groupby(valid_keys, dropna=False):
        labels = group_df["labels"].values
        probs  = group_df["attack_prob"].values

        if len(np.unique(labels)) < 2:
            m = {"roc_auc": float("nan"), "eer": float("nan"),
                 "apcer": float("nan"), "bpcer": float("nan"), "acer": float("nan")}
        else:
            m = compute_metrics(labels, probs, threshold)

        row = dict(zip(valid_keys, group_vals if isinstance(group_vals, tuple) else [group_vals]))
        row["n_samples"] = len(group_df)
        row.update({k: m.get(k) for k in ["roc_auc", "eer", "apcer", "bpcer", "acer", "accuracy"]})
        rows.append(row)

    return pd.DataFrame(rows)
