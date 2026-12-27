"""Stage-1 trainer: WaveDINOv3 expert standalone fine-tune."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
for p in (str(_HERE), str(_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
from torch.utils.data import DataLoader

from src.training.train import _build_balanced_sampler, _macro_auc
from src.training.engine import train_epoch, eval_epoch
from src.training.losses import UADLoss
from src.datasets.uad_dataset import UADDataset
from src.datasets.transforms import get_train_transform, get_val_transform
from src.evaluation.metrics import compute_metrics
from src.utils.config import load_config
from src.utils.io import ensure_dir, save_config_snapshot, save_json, manifest_hash
from src.utils.logger import get_logger
from src.utils.seed import set_seed

from models.hybrid_wavelet_dinov3 import HybridWaveletDINOv3

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train WaveDINOv3 expert (stage 1)")
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-epochs", type=int, default=None)
    args, overrides = parser.parse_known_args()

    cfg = load_config(str(_ROOT / "configs" / "base.yaml"), args.config,
                      overrides=overrides or None)
    if args.max_epochs is not None:
        cfg.training.max_epochs = args.max_epochs
    set_seed(cfg.training.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    manifest_path = cfg.get_nested(
        "dataset.manifest_path",
        f"data/manifests/{cfg.dataset.dataset_profile}_full.csv",
    )
    if not Path(manifest_path).exists():
        alt = _ROOT / manifest_path
        if alt.exists():
            manifest_path = str(alt)
        else:
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    input_mode = cfg.get_nested("model.input_mode", "rgb_fft")

    use_robust = bool(cfg.get_nested("training.robust_aug", False))
    if use_robust:
        from robust_transform import get_robust_train_transform
        rgb_train_tf = get_robust_train_transform(cfg.preprocessing.face_size)
        logger.info("Using STRONG capture-condition augmentation (robust_aug=true)")
    else:
        rgb_train_tf = get_train_transform(cfg.preprocessing.face_size)

    train_ds = UADDataset(
        manifest_path, split="train", input_mode=input_mode,
        rgb_transform=rgb_train_tf,
        fft_transform=get_train_transform(cfg.preprocessing.fft_size),
        missing_policy="raise",
    )
    val_ds = UADDataset(
        manifest_path, split="val", input_mode=input_mode,
        rgb_transform=get_val_transform(cfg.preprocessing.face_size),
        fft_transform=get_val_transform(cfg.preprocessing.fft_size),
        missing_policy="raise",
    )
    if len(train_ds) == 0:
        raise RuntimeError("Training set empty. Check manifest/splits.")
    logger.info("train=%d  val=%d", len(train_ds), len(val_ds))

    samp_cfg = getattr(cfg.dataset, "sampler", None)
    freeze_dino = bool(cfg.get_nested("model.freeze_dino", False))
    train_sampler = None
    if (samp_cfg is not None
            and getattr(samp_cfg, "type", None) == "dataset_label_balanced"
            and freeze_dino):
        train_sampler = _build_balanced_sampler(train_ds)
        logger.info("Using dataset+label balanced sampler (frozen backbone)")
    elif samp_cfg is not None and not freeze_dino:
        logger.info("Balanced sampler requested but backbone is trainable - "
                    "using plain shuffle (balancing hurts finetune).")

    train_loader = DataLoader(train_ds, batch_size=cfg.training.batch_size,
                              shuffle=(train_sampler is None), sampler=train_sampler,
                              num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=cfg.training.batch_size,
                            shuffle=False, num_workers=0, pin_memory=False)

    model = HybridWaveletDINOv3(cfg.model).to(device)
    loss_fn = UADLoss(cfg.training)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_total     = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in trainable_params)
    logger.info("Params: total=%s  trainable=%s  (%.1f%% trainable)",
                f"{n_total:,}", f"{n_trainable:,}",
                100.0 * n_trainable / max(n_total, 1))

    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.training.lr,
                                  weight_decay=getattr(cfg.training, "weight_decay", 1e-4))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.training.max_epochs)

    ckpt_dir = Path(ensure_dir(cfg.output.checkpoint_dir))
    save_config_snapshot(cfg, ckpt_dir)
    try:
        mh = manifest_hash(manifest_path)
    except Exception:
        mh = "unknown"
    logger.info("Manifest hash: %s (%s)", mh, manifest_path)

    monitor  = getattr(cfg.training, "early_stop_metric", "val_macro_auc")
    patience = int(getattr(cfg.training, "early_stop_patience", 5))
    best_primary = -1.0
    best_auc = 0.0
    best_acer = 1.0
    no_improve = 0

    def _save(tag, epoch, metrics):
        torch.save({
            "model_state_dict": model.state_dict(),
            "epoch": epoch, "metrics": metrics,
            "model_name": cfg.model.name, "manifest_hash": mh,
            "config": cfg.to_plain_dict() if hasattr(cfg, "to_plain_dict") else {},
        }, ckpt_dir / f"{tag}.pt")

    for epoch in range(1, cfg.training.max_epochs + 1):
        train_losses = train_epoch(model, train_loader, optimizer, loss_fn, device)
        val_losses, preds = eval_epoch(model, val_loader, loss_fn, device)
        tr_loss  = train_losses.get("loss", train_losses.get("total", 0.0)) \
            if isinstance(train_losses, dict) else float(train_losses)
        val_loss = val_losses.get("loss", val_losses.get("total", 0.0)) \
            if isinstance(val_losses, dict) else float(val_losses)
        m = compute_metrics(preds["labels"], preds["attack_prob"], threshold=0.5)
        val_macro = _macro_auc(preds["labels"], preds["attack_prob"],
                               preds["dataset_names"])
        primary = val_macro if monitor == "val_macro_auc" else m["roc_auc"]

        logger.info("Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | AUC=%.4f | "
                    "MacroAUC=%.4f | ACER=%.4f",
                    epoch, cfg.training.max_epochs, tr_loss, val_loss,
                    m["roc_auc"], val_macro, m["acer"])

        metrics = {"auc": m["roc_auc"], "acer": m["acer"], "macro_auc": val_macro}
        _save("last", epoch, metrics)
        if m["roc_auc"] > best_auc:
            best_auc = m["roc_auc"]; _save("best_auc", epoch, metrics)
        if m["acer"] < best_acer:
            best_acer = m["acer"]; _save("best_acer", epoch, metrics)

        if primary > best_primary + 1e-6:
            best_primary = primary; no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info("Early stop at epoch %d - no %s improvement for %d.",
                            epoch, monitor, patience)
                break
        scheduler.step()

    logger.info("Stage-1 complete. Best AUC=%.4f  Best ACER=%.4f", best_auc, best_acer)
    save_json({"best_auc": best_auc, "best_acer": best_acer, "manifest_hash": mh},
              str(ckpt_dir / "train_summary.json"))


if __name__ == "__main__":
    main()
