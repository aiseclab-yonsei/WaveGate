"""Generic protocol evaluator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.group_metrics import compute_group_metrics
from src.evaluation.metrics import compute_metrics


class GenericProtocolEvaluator:
    """Evaluates model predictions with generic grouping."""

    def __init__(self, group_keys: list[str] | None = None) -> None:
        self.group_keys = group_keys or [
            "dataset_name", "label_domain", "attack_family", "attack_name"
        ]

    def run(
        self,
        preds_df: pd.DataFrame,
        threshold: float = 0.5,
    ) -> dict:
        """Run the evaluation protocol."""
        overall = compute_metrics(
            preds_df["labels"].values,
            preds_df["attack_prob"].values,
            threshold,
        )
        group = compute_group_metrics(preds_df, self.group_keys, threshold)
        return {"overall": overall, "group": group}
