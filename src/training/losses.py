"""Multi-task loss functions."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


IGNORE_INDEX = -100


class UADLoss(nn.Module):
    """Combined multi-task loss for UAD experiments."""

    def __init__(self, cfg) -> None:
        super().__init__()
        weights = getattr(cfg, "loss_weights", {})
        if isinstance(weights, dict):
            self.w_live   = float(weights.get("live_attack", 1.0))
            self.w_domain = float(weights.get("domain", 0.5))
            self.w_atk    = float(weights.get("attack_type", 0.3))
            self.w_aux    = float(weights.get("aux_align", 0.5))
        else:
            self.w_live   = float(getattr(weights, "live_attack", 1.0))
            self.w_domain = float(getattr(weights, "domain", 0.5))
            self.w_atk    = float(getattr(weights, "attack_type", 0.3))
            self.w_aux    = float(getattr(weights, "aux_align", 0.5))

        smoothing = getattr(cfg, "label_smoothing", 0.0)
        self.ce_live   = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX, label_smoothing=smoothing)
        self.ce_domain = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
        self.ce_atk    = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
        self.ce_aux    = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX, label_smoothing=smoothing)

    def forward(self, outputs: dict, batch: dict) -> dict[str, torch.Tensor]:
        """Compute combined loss."""
        label  = batch["label"]
        losses: dict[str, torch.Tensor] = {}

        losses["live_attack"] = self.ce_live(outputs["logits"], label)
        total = self.w_live * losses["live_attack"]

        if "domain_logits" in outputs:
            domain = batch["domain"]
            if (domain != IGNORE_INDEX).any():
                losses["domain"] = self.ce_domain(outputs["domain_logits"], domain)
                total = total + self.w_domain * losses["domain"]

        if "attack_type_logits" in outputs:
            atk = batch["attack_type"]
            if (atk != IGNORE_INDEX).any():
                losses["attack_type"] = self.ce_atk(outputs["attack_type_logits"], atk)
                total = total + self.w_atk * losses["attack_type"]

        if "aux_logits" in outputs:
            losses["aux_align"] = self.ce_aux(outputs["aux_logits"], label)
            total = total + self.w_aux * losses["aux_align"]

        losses["total"] = total
        return losses
