"""Route model outputs and batch labels to loss and metric functions."""

from __future__ import annotations

from typing import Any

import torch


def extract_predictions(outputs: dict) -> dict[str, torch.Tensor]:
    """Extract probability scores from logits."""
    probs = torch.softmax(outputs["logits"], dim=-1)
    result: dict[str, torch.Tensor] = {
        "attack_prob": probs[:, 1],
        "live_prob":   probs[:, 0],
    }
    if "domain_logits" in outputs:
        result["domain_probs"] = torch.softmax(outputs["domain_logits"], dim=-1)
    if "attack_type_logits" in outputs:
        result["attack_type_probs"] = torch.softmax(outputs["attack_type_logits"], dim=-1)
    return result
