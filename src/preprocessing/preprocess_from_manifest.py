"""Run RGB crop + FFT generation for all rows in a manifest CSV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
from tqdm import tqdm

from src.preprocessing.detect_faces import crop_face
from src.preprocessing.make_fft import save_fft_image
from src.utils.config import load_config
from src.utils.io import ensure_dir, save_csv, save_json
from src.utils.logger import get_logger

logger = get_logger(__name__)


def preprocess_manifest(
    manifest_path: str | Path,
    cfg,
    limit: int | None = None,
    overwrite: bool = False,
) -> dict:
    df = pd.read_csv(manifest_path)
    if limit is not None:
        df = df.head(limit)

    face_size = cfg.preprocessing.face_size
    fft_size = cfg.preprocessing.fft_size
    prep_ver = cfg.preprocessing.preprocess_version
    crop_ver = cfg.preprocessing.crop_version

    failed_rows: list[dict] = []
    n_processed = 0
    n_skipped = 0
    n_no_target = 0

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Preprocessing"):
        rgb_val = row["rgb_path"]
        fft_val = row["fft_path"]
        if (pd.isna(rgb_val) or pd.isna(fft_val)
                or not str(rgb_val).strip() or not str(fft_val).strip()):
            n_no_target += 1
            continue
        rgb_path = Path(str(rgb_val))
        fft_path = Path(str(fft_val))

        if not overwrite and rgb_path.exists() and fft_path.exists():
            n_skipped += 1
            continue

        try:
            orig = Path(row["original_path"])
            if not orig.exists():
                raise FileNotFoundError(f"Source image not found: {orig}")

            rgb_arr, fallback = crop_face(orig, output_size=face_size)
            ensure_dir(rgb_path.parent)
            from PIL import Image
            Image.fromarray(rgb_arr, "RGB").save(rgb_path)

            save_fft_image(rgb_path, fft_path, output_size=fft_size)

            n_processed += 1
        except Exception as exc:
            logger.error("Failed sample %s: %s", row.get("sample_id", idx), exc)
            failed_rows.append({"sample_id": row.get("sample_id", str(idx)), "error": str(exc)})

    if failed_rows:
        failed_csv = Path(cfg.preprocessing.failed_csv)
        save_csv(pd.DataFrame(failed_rows), failed_csv)
        logger.warning("Saved %d failed samples -> %s", len(failed_rows), failed_csv)

    summary = {
        "total": len(df),
        "processed": n_processed,
        "skipped": n_skipped,
        "no_target": n_no_target,
        "failed": len(failed_rows),
        "preprocess_version": prep_ver,
        "crop_version": crop_ver,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess manifest rows")
    parser.add_argument("--config", default="configs/experiment_wavedino_npr_gated_balanced.yaml")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args, overrides = parser.parse_known_args()

    cfg = load_config("configs/base.yaml", args.config, overrides=overrides or None)
    summary = preprocess_manifest(args.manifest, cfg, limit=args.limit, overwrite=args.overwrite)
    logger.info("Done: %s", summary)


if __name__ == "__main__":
    main()
