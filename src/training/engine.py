"""Training and validation engine: single-epoch loops."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.training.losses import UADLoss
from src.training.task_router import extract_predictions
from src.utils.logger import get_logger

logger = get_logger(__name__)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: UADLoss,
    device: torch.device,
    gradient_clip: float = 1.0,
) -> dict[str, float]:
    """Run one training epoch."""
    model.train()
    total_losses: dict[str, float] = {}
    n_batches = 0

    for batch in tqdm(loader, desc="Train", leave=False):
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}

        optimizer.zero_grad()
        outputs = model(batch)
        losses = loss_fn(outputs, batch)
        losses["total"].backward()

        if gradient_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)

        optimizer.step()

        for k, v in losses.items():
            total_losses[k] = total_losses.get(k, 0.0) + v.item()
        n_batches += 1

    return {k: v / max(n_batches, 1) for k, v in total_losses.items()}


@torch.no_grad()
def eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: UADLoss,
    device: torch.device,
) -> tuple[dict[str, float], dict]:
    """Run one evaluation epoch."""
    model.eval()
    total_losses: dict[str, float] = {}
    n_batches = 0

    all_probs:   list[torch.Tensor] = []
    all_labels:  list[torch.Tensor] = []
    all_domains: list[torch.Tensor] = []
    all_ids:     list[str] = []
    all_ds:      list[str] = []

    for batch in tqdm(loader, desc="Eval", leave=False):
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}

        outputs = model(batch)
        losses  = loss_fn(outputs, batch)
        preds   = extract_predictions(outputs)

        for k, v in losses.items():
            total_losses[k] = total_losses.get(k, 0.0) + v.item()
        n_batches += 1

        all_probs.append(preds["attack_prob"].cpu())
        all_labels.append(batch["label"].cpu())
        all_domains.append(batch["domain"].cpu())
        all_ids.extend(batch["sample_id"])
        all_ds.extend(batch["dataset_name"])

    avg_losses = {k: v / max(n_batches, 1) for k, v in total_losses.items()}
    predictions = {
        "attack_prob":   torch.cat(all_probs).numpy(),
        "labels":        torch.cat(all_labels).numpy(),
        "domains":       torch.cat(all_domains).numpy(),
        "sample_ids":    all_ids,
        "dataset_names": all_ds,
    }
    return avg_losses, predictions
