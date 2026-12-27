"""Main training script."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.datasets.transforms import get_train_transform, get_val_transform
from src.datasets.uad_dataset import UADDataset
from src.models.model_factory import build_model
from src.training.engine import eval_epoch, train_epoch
from src.training.losses import UADLoss
from src.utils.config import load_config
from src.utils.io import ensure_dir, manifest_hash, save_config_snapshot, save_json
from src.utils.logger import get_logger
from src.utils.seed import set_seed

logger = get_logger(__name__)


def _build_balanced_sampler(train_ds, samp_cfg=None) -> WeightedRandomSampler:
    df = train_ds.df

    def _cfg(name, default):
        if samp_cfg is None:
            return default
        val = getattr(samp_cfg, name, None)
        return default if val is None else val

    group_key = list(_cfg("group_key", ["dataset_name", "label_live_attack"]))
    alpha      = float(_cfg("temperature", 1.0))
    max_repeat = _cfg("max_repeat", None)

    parts = []
    for col in group_key:
        if col in df.columns:
            parts.append(df[col].astype(str).fillna("na"))
        else:
            logger.warning("Sampler group_key column '%s' not in manifest - "
                           "treated as constant", col)
            parts.append(pd.Series(["na"] * len(df), index=df.index))
    key = parts[0]
    for p in parts[1:]:
        key = key + "|" + p

    counts = key.value_counts()
    n_total = float(len(df))

    group_w = {g: (1.0 / float(n)) ** alpha for g, n in counts.items()}

    if max_repeat is not None:
        max_repeat = float(max_repeat)
        total_w = sum(group_w[g] * counts[g] for g in counts.index)
        clipped = []
        for g in counts.index:
            expected = (group_w[g] / total_w) * n_total
            if expected > max_repeat:
                group_w[g] *= max_repeat / expected
                clipped.append((g, round(expected, 2)))
        if clipped:
            logger.info("Sampler max_repeat=%.1f clipped %d group(s): %s",
                        max_repeat, len(clipped), clipped)

    weights = key.map(group_w).to_numpy(dtype="float64").copy()

    w_sum = weights.sum()
    logger.info("Balanced sampler: groups=%d  key=%s  temperature=%.2f  max_repeat=%s",
                len(counts), group_key, alpha,
                "none" if max_repeat is None else f"{max_repeat:g}")
    for g in counts.index:
        share = group_w[g] * counts[g] / w_sum
        exp_rep = (group_w[g] / w_sum) * n_total
        logger.info("    %-40s n=%-7d share=%.4f  exp_repeat=%.2f",
                    g, int(counts[g]), share, exp_rep)

    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def _macro_auc(labels, scores, ds_names) -> float:
    from sklearn.metrics import roc_auc_score
    ds = np.asarray(ds_names)
    y = np.asarray(labels)
    s = np.asarray(scores)
    aucs = []
    for d in np.unique(ds):
        m = ds == d
        if y[m].min() == y[m].max():
            continue
        aucs.append(roc_auc_score(y[m], s[m]))
    return float(np.mean(aucs)) if aucs else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Train UAD model")
    parser.add_argument("--config", default="configs/experiment_wavedino_npr_gated_balanced.yaml")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--dummy", action="store_true")
    args, overrides = parser.parse_known_args()

    cfg = load_config("configs/base.yaml", args.config, overrides=overrides or None)
    if args.max_epochs is not None:
        cfg.training.max_epochs = args.max_epochs

    set_seed(cfg.training.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    manifest_path = cfg.get_nested("dataset.manifest_path",
                                    f"data/manifests/{cfg.dataset.dataset_profile}_full.csv")
    if not args.dummy and not Path(manifest_path).exists():
        raise SystemExit(f"Manifest not found: {manifest_path}. See Setup in README.md.")
    if args.dummy:
        logger.info("Generating dummy manifest...")
        from src.preprocessing.build_manifest import build
        manifest_path = str(build(args.config, dummy=True, overwrite=True))

    missing_policy = "dummy" if args.dummy else "raise"

    train_ds = UADDataset(
        manifest_path, split="train", input_mode=cfg.model.input_mode,
        rgb_transform=get_train_transform(cfg.preprocessing.face_size),
        fft_transform=get_train_transform(cfg.preprocessing.fft_size),
        missing_policy=missing_policy,
    )
    val_ds = UADDataset(
        manifest_path, split="val", input_mode=cfg.model.input_mode,
        rgb_transform=get_val_transform(cfg.preprocessing.face_size),
        fft_transform=get_val_transform(cfg.preprocessing.fft_size),
        missing_policy=missing_policy,
    )
    if len(train_ds) == 0:
        raise RuntimeError("Training set is empty. Check manifest and splits.")

    samp_cfg = getattr(cfg.dataset, "sampler", None)
    train_sampler = None
    if samp_cfg is not None and getattr(samp_cfg, "type", None) == "dataset_label_balanced":
        train_sampler = _build_balanced_sampler(train_ds, samp_cfg)
    train_loader = DataLoader(train_ds, batch_size=cfg.training.batch_size,
                              shuffle=(train_sampler is None), sampler=train_sampler,
                              num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.training.batch_size,
                              shuffle=False, num_workers=0, pin_memory=False)

    model = build_model(cfg).to(device)
    loss_fn = UADLoss(cfg.training)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_total       = sum(p.numel() for p in model.parameters())
    n_trainable   = sum(p.numel() for p in trainable_params)
    n_frozen      = n_total - n_trainable
    logger.info(
        "Params: total=%s  trainable=%s  frozen=%s  (%.1f%% trainable)",
        f"{n_total:,}", f"{n_trainable:,}", f"{n_frozen:,}",
        100.0 * n_trainable / max(n_total, 1),
    )

    optimizer = torch.optim.AdamW(
        trainable_params, lr=cfg.training.lr, weight_decay=cfg.training.weight_decay
    )
    n_optim = sum(p.numel() for group in optimizer.param_groups for p in group["params"])
    logger.info("Optimizer params: %s", f"{n_optim:,}")
    if n_optim != n_trainable:
        raise RuntimeError(
            f"Optimizer holds {n_optim:,} params but trainable={n_trainable:,}. "
            "Mismatch - refusing to start training."
        )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.training.max_epochs
    )

    ckpt_dir = ensure_dir(cfg.output.checkpoint_dir)
    save_config_snapshot(cfg, ckpt_dir)

    try:
        train_manifest_hash = manifest_hash(manifest_path)
        logger.info("Manifest hash: %s (%s)", train_manifest_hash, manifest_path)
    except Exception as exc:
        logger.warning("Could not compute manifest hash: %s", exc)
        train_manifest_hash = "unknown"

    best_auc  = 0.0
    best_acer = float("inf")

    monitor = getattr(cfg.training, "early_stop_metric", None)
    patience = int(getattr(cfg.training, "early_stop_patience", 0) or 0)
    best_primary = -float("inf")
    epochs_no_improve = 0

    for epoch in range(1, cfg.training.max_epochs + 1):
        train_losses = train_epoch(model, train_loader, optimizer, loss_fn, device,
                                   cfg.training.gradient_clip)
        val_losses, preds = eval_epoch(model, val_loader, loss_fn, device)
        scheduler.step()

        from src.evaluation.metrics import compute_metrics
        metrics = compute_metrics(preds["labels"], preds["attack_prob"])
        auc  = metrics["roc_auc"]
        acer = metrics["acer"]
        val_macro_auc = _macro_auc(preds["labels"], preds["attack_prob"],
                                   preds["dataset_names"])
        primary = val_macro_auc if monitor == "val_macro_auc" else auc

        logger.info(
            "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | AUC=%.4f | "
            "MacroAUC=%.4f | ACER=%.4f",
            epoch, cfg.training.max_epochs,
            train_losses.get("total", 0), val_losses.get("total", 0),
            auc, val_macro_auc, acer,
        )

        def _save_ckpt(name: str) -> None:
            path = ckpt_dir / name
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_auc": best_auc,
                "best_acer": best_acer,
                "metrics": metrics,
                "config": cfg.to_plain_dict(),
                "manifest_hash": train_manifest_hash,
                "manifest_path": str(manifest_path),
                "model_name": cfg.model.name,
            }, path)

        metrics["macro_auc"] = val_macro_auc

        _save_ckpt("last.pt")
        if primary > best_primary + 1e-6:
            best_primary = primary
            best_auc = auc
            epochs_no_improve = 0
            _save_ckpt("best_auc.pt")
        else:
            epochs_no_improve += 1
        if acer < best_acer:
            best_acer = acer
            _save_ckpt("best_acer.pt")

        if patience and epochs_no_improve >= patience:
            logger.info("Early stop at epoch %d - no %s improvement for %d epoch(s).",
                        epoch, monitor or "val_auc", patience)
            break

    logger.info("Training complete. Best AUC=%.4f, Best ACER=%.4f", best_auc, best_acer)


if __name__ == "__main__":
    main()
