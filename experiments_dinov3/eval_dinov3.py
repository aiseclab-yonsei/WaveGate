"""Independent evaluator for the DINOv3+NPR gated hybrid."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
for p in (str(_HERE), str(_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.datasets.transforms import get_val_transform
from src.datasets.uad_dataset import UADDataset
from src.evaluation.protocol_eval import GenericProtocolEvaluator
from src.evaluation.thresholding import select_threshold
from src.training.engine import eval_epoch
from src.training.losses import UADLoss
from src.utils.config import load_config
from src.utils.io import (ensure_dir, save_csv, save_json,
                          manifest_hash, file_hash)
from src.utils.logger import get_logger
from src.utils.seed import set_seed

from models.hybrid_dinov3_npr import HybridDINOv3NPR

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DINOv3+NPR gated")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", default=None,
                        help="Override the manifest (cross-dataset / NFS / OULU). "
                             "Defaults to cfg.dataset.manifest_path.")
    parser.add_argument("--model-tag", default=None,
                        help="Output filename tag; avoids collision with the "
                             "DINOv2 results that share the tables dir.")
    parser.add_argument("--threshold", type=float, default=None,
                        help="External decision threshold. When set, the val "
                             "pass is SKIPPED (strict zero-shot on a held-out "
                             "dataset such as OULU-NPU). Pass the model's own "
                             "6-dataset val-EER threshold.")
    args, overrides = parser.parse_known_args()

    cfg = load_config(str(_ROOT / "configs" / "base.yaml"), args.config,
                      overrides=overrides or None)
    set_seed(cfg.training.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    input_mode = cfg.get_nested("model.input_mode", "rgb_fft")

    manifest_path = args.manifest or cfg.get_nested(
        "dataset.manifest_path",
        f"data/manifests/{cfg.dataset.dataset_profile}_full.csv",
    )
    if not Path(manifest_path).exists():
        alt = _ROOT / manifest_path
        if alt.exists():
            manifest_path = str(alt)
        else:
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    logger.info("Manifest: %s", manifest_path)

    model = HybridDINOv3NPR(cfg.model).to(device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        logger.warning("Gated ckpt non-strict load: missing=%d unexpected=%d "
                       "(first missing: %s; first unexpected: %s)",
                       len(missing), len(unexpected), missing[:1], unexpected[:1])
    else:
        logger.info("Gated checkpoint loaded cleanly from %s", args.checkpoint)
    model.eval()
    loss_fn = UADLoss(cfg.training)

    ckpt_model_name = ckpt.get("model_name", cfg.model.name) if isinstance(ckpt, dict) else cfg.model.name
    ckpt_manifest_hash = ckpt.get("manifest_hash", "unknown") if isinstance(ckpt, dict) else "unknown"

    if args.threshold is not None:
        threshold = float(args.threshold)
        th_source = "external"
        logger.info("Using externally provided threshold=%.4f (strict zero-shot)", threshold)
    else:
        val_ds = UADDataset(manifest_path, split="val", input_mode=input_mode,
                            rgb_transform=get_val_transform(), fft_transform=get_val_transform(),
                            missing_policy="raise")
        if len(val_ds) == 0:
            raise RuntimeError(
                "Val split empty and no --threshold given. Pass --threshold X "
                "(the model's 6-dataset val-EER) for strict zero-shot.")
        val_loader = DataLoader(val_ds, batch_size=cfg.training.batch_size,
                                shuffle=False, num_workers=0)
        _, val_preds = eval_epoch(model, val_loader, loss_fn, device)
        threshold, th_source = select_threshold(
            val_preds["labels"], val_preds["attack_prob"],
            method=cfg.evaluation.threshold_source)
        logger.info("Selected threshold=%.4f from %s", threshold, th_source)

    test_ds = UADDataset(manifest_path, split="test", input_mode=input_mode,
                         rgb_transform=get_val_transform(), fft_transform=get_val_transform(),
                         missing_policy="raise")
    test_loader = DataLoader(test_ds, batch_size=cfg.training.batch_size,
                             shuffle=False, num_workers=0)
    _, test_preds = eval_epoch(model, test_loader, loss_fn, device)

    manifest_df = pd.read_csv(manifest_path)
    test_df = manifest_df[manifest_df["split"] == "test"].reset_index(drop=True)
    preds_df = pd.DataFrame({
        "labels":       test_preds["labels"],
        "attack_prob":  test_preds["attack_prob"],
        "sample_id":    test_preds["sample_ids"],
        "dataset_name": test_preds["dataset_names"],
    })
    for col in ["label_domain", "attack_family", "attack_name"]:
        if col in test_df.columns:
            preds_df[col] = test_df[col].values[:len(preds_df)]

    evaluator = GenericProtocolEvaluator(cfg.evaluation.group_keys)
    results = evaluator.run(preds_df, threshold)

    out_dir = ensure_dir(cfg.output.table_dir)
    eval_manifest_hash = manifest_hash(manifest_path)
    eval_manifest_file_md5 = file_hash(manifest_path)
    output_tag = args.model_tag or ckpt_model_name

    eval_payload = {
        "overall": results["overall"],
        "threshold": threshold,
        "threshold_source": th_source,
        "model_name": ckpt_model_name,
        "model_tag": output_tag,
        "checkpoint": str(args.checkpoint),
        "manifest_hash": eval_manifest_hash,
        "manifest_file_md5": eval_manifest_file_md5,
        "checkpoint_manifest_hash": ckpt_manifest_hash,
        "manifest_path": str(manifest_path),
    }
    save_json(eval_payload, cfg.output.report_dir + f"/eval_results_{output_tag}.json")
    save_csv(results["group"], out_dir / f"group_metrics_{output_tag}.csv")

    preds_out = preds_df[["sample_id", "dataset_name", "labels", "attack_prob"]].copy()
    preds_out["threshold"] = threshold
    preds_out["pred"] = (preds_out["attack_prob"] >= threshold).astype(int)
    preds_out["split"] = "test"
    preds_out["model_name"] = ckpt_model_name
    preds_out["checkpoint"] = str(args.checkpoint)
    preds_out["manifest_hash"] = str(eval_manifest_hash)
    preds_out["manifest_file_md5"] = str(eval_manifest_file_md5)
    preds_out["checkpoint_manifest_hash"] = str(ckpt_manifest_hash)
    for col in ["label_domain", "attack_family"]:
        if col in preds_df.columns:
            preds_out[col] = preds_df[col].values
    if "video_id" in test_df.columns:
        vid_map = dict(zip(test_df["sample_id"].astype(str), test_df["video_id"].astype(str)))
        preds_out["video_id"] = preds_out["sample_id"].astype(str).map(vid_map)
    if "attack_subtype" in test_df.columns:
        st_map = dict(zip(test_df["sample_id"].astype(str), test_df["attack_subtype"].astype(str)))
        preds_out["attack_subtype"] = preds_out["sample_id"].astype(str).map(st_map)
    save_csv(preds_out, out_dir / f"predictions_{output_tag}.csv")

    from src.training.train import _macro_auc
    macro = _macro_auc(preds_df["labels"].values, preds_df["attack_prob"].values,
                       preds_df["dataset_name"].values)
    logger.info("DONE tag=%s | Overall AUC=%.4f | MacroAUC=%.4f | ACER=%.4f | th=%.4f(%s)",
                output_tag, results["overall"]["roc_auc"], macro,
                results["overall"]["acer"], threshold, th_source)


if __name__ == "__main__":
    main()
