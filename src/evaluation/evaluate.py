"""Evaluation script: load checkpoint, run on test set, save results."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.datasets.transforms import get_val_transform
from src.datasets.uad_dataset import UADDataset
from src.evaluation.protocol_eval import GenericProtocolEvaluator
from src.evaluation.thresholding import select_threshold
from src.models.model_factory import build_model, load_checkpoint
from src.training.engine import eval_epoch
from src.training.losses import UADLoss
from src.utils.config import load_config
from src.utils.io import ensure_dir, save_csv, save_json, manifest_hash, file_hash
from src.utils.logger import get_logger
from src.utils.seed import set_seed

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate UAD model")
    parser.add_argument("--config", default="configs/experiment_wavedino_npr_gated_balanced.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dummy", action="store_true")
    parser.add_argument("--model-tag", default=None,
                        help="Override output filename tag (avoids collision "
                             "when multiple configs share the same model.name).")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Externally provided decision threshold. When set, "
                             "the val pass is SKIPPED entirely - required for "
                             "strict zero-shot evaluation on a held-out dataset "
                             "such as OULU-NPU. Pass the threshold from the "
                             "model's original 6-dataset eval JSON.")
    args, overrides = parser.parse_known_args()

    cfg = load_config("configs/base.yaml", args.config, overrides=overrides or None)
    set_seed(cfg.training.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pre_ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ckpt_model_name = pre_ckpt.get("model_name")
    if ckpt_model_name and ckpt_model_name != cfg.model.name:
        logger.info("Checkpoint model_name=%s overrides cfg.model.name=%s",
                    ckpt_model_name, cfg.model.name)
        cfg.model.name = ckpt_model_name
        ckpt_cfg = pre_ckpt.get("config", {})
        ckpt_input_mode = ckpt_cfg.get("model", {}).get("input_mode") if isinstance(ckpt_cfg, dict) else None
        if ckpt_input_mode:
            cfg.model.input_mode = ckpt_input_mode
    del pre_ckpt

    manifest_path = cfg.get_nested("dataset.manifest_path",
                                   f"data/manifests/{cfg.dataset.dataset_profile}_full.csv")
    if not args.dummy and not Path(manifest_path).exists():
        raise SystemExit(f"Manifest not found: {manifest_path}. See Setup in README.md.")
    if args.dummy:
        from src.preprocessing.build_manifest import build
        manifest_path = str(build(args.config, dummy=True, overwrite=False))

    missing_policy = "dummy" if args.dummy else "raise"

    test_ds = UADDataset(manifest_path, split="test", input_mode=cfg.model.input_mode,
                         rgb_transform=get_val_transform(), fft_transform=get_val_transform(),
                         missing_policy=missing_policy)
    test_loader = DataLoader(test_ds, batch_size=cfg.training.batch_size, shuffle=False, num_workers=0)

    model = build_model(cfg).to(device)
    load_checkpoint(model, args.checkpoint, device=str(device))
    loss_fn = UADLoss(cfg.training)

    if args.threshold is not None:
        threshold = float(args.threshold)
        th_source = "external"
        logger.info("Using externally provided threshold=%.4f (strict zero-shot)",
                    threshold)
    else:
        val_ds = UADDataset(manifest_path, split="val", input_mode=cfg.model.input_mode,
                            rgb_transform=get_val_transform(), fft_transform=get_val_transform(),
                            missing_policy=missing_policy)
        if len(val_ds) == 0:
            raise RuntimeError(
                "Validation split is empty in this manifest but no --threshold "
                "was provided. Pass --threshold X (e.g. from the model's original "
                "eval JSON) for strict zero-shot, or add val rows for calibrated mode."
            )
        val_loader = DataLoader(val_ds, batch_size=cfg.training.batch_size, shuffle=False, num_workers=0)
        _, val_preds = eval_epoch(model, val_loader, loss_fn, device)
        threshold, th_source = select_threshold(
            val_preds["labels"], val_preds["attack_prob"],
            method=cfg.evaluation.threshold_source,
        )
        logger.info("Selected threshold=%.4f from %s", threshold, th_source)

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

    ckpt_meta = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ckpt_manifest_hash = ckpt_meta.get("manifest_hash", "unknown")
    eval_manifest_hash = manifest_hash(manifest_path)
    eval_manifest_file_md5 = file_hash(manifest_path)
    ckpt_model_name = ckpt_meta.get("model_name", cfg.model.name)

    eval_payload = {
        "overall": results["overall"],
        "threshold": threshold,
        "threshold_source": th_source,
        "model_name": ckpt_model_name,
        "checkpoint": str(args.checkpoint),
        "manifest_hash": eval_manifest_hash,
        "manifest_file_md5": eval_manifest_file_md5,
        "checkpoint_manifest_hash": ckpt_manifest_hash,
        "manifest_path": str(manifest_path),
    }
    output_tag = args.model_tag or ckpt_model_name
    eval_payload["model_tag"] = output_tag
    save_json(eval_payload, cfg.output.report_dir + "/eval_results.json")
    save_json(eval_payload, cfg.output.report_dir + f"/eval_results_{output_tag}.json")
    save_csv(results["group"], out_dir / "group_metrics.csv")
    save_csv(results["group"], out_dir / f"group_metrics_{output_tag}.csv")

    preds_out = preds_df[["sample_id", "dataset_name", "labels", "attack_prob"]].copy()
    preds_out["threshold"] = threshold
    preds_out["pred"] = (preds_out["attack_prob"] >= threshold).astype(int)
    preds_out["split"]         = "test"
    preds_out["model_name"]    = ckpt_model_name
    preds_out["checkpoint"]    = str(args.checkpoint)
    preds_out["manifest_hash"] = str(eval_manifest_hash)
    preds_out["manifest_file_md5"] = str(eval_manifest_file_md5)
    preds_out["checkpoint_manifest_hash"] = str(ckpt_manifest_hash)
    if "label_domain" in preds_df.columns:
        preds_out["label_domain"] = preds_df["label_domain"].values
    if "attack_family" in preds_df.columns:
        preds_out["attack_family"] = preds_df["attack_family"].values
    if "video_id" in test_df.columns:
        vid_map = dict(zip(test_df["sample_id"].astype(str),
                           test_df["video_id"].astype(str)))
        preds_out["video_id"] = preds_out["sample_id"].astype(str).map(vid_map)
    if "attack_subtype" in test_df.columns:
        st_map = dict(zip(test_df["sample_id"].astype(str),
                          test_df["attack_subtype"].astype(str)))
        preds_out["attack_subtype"] = preds_out["sample_id"].astype(str).map(st_map)
    save_csv(preds_out, out_dir / f"predictions_{output_tag}.csv")

    logger.info("Overall: AUC=%.4f ACER=%.4f (model=%s, tag=%s)",
                results["overall"]["roc_auc"], results["overall"]["acer"],
                ckpt_model_name, output_tag)


if __name__ == "__main__":
    main()
