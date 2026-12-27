"""Build canonical manifest from dataset adapters."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.datasets.adapter_factory import create_adapter
from src.utils.config import load_config
from src.utils.io import ensure_dir, save_json
from src.utils.logger import get_logger
from src.utils.seed import set_seed

logger = get_logger(__name__)


def build(
    config_path: str,
    dummy: bool = False,
    overwrite: bool = False,
    overrides: list[str] | None = None,
) -> Path:
    """Run the manifest build pipeline."""
    cfg = load_config("configs/base.yaml", config_path, overrides=overrides or None)
    set_seed(cfg.training.seed)

    manifest_dir = Path(cfg.dataset.manifest_dir)
    ensure_dir(manifest_dir)

    profile = cfg.dataset.dataset_profile
    suffix = "dummy" if dummy else "full"
    out_path = manifest_dir / f"{profile}_{suffix}.csv"

    if out_path.exists() and not overwrite:
        logger.info("Manifest already exists at %s. Use --overwrite to rebuild.", out_path)
        return out_path

    if out_path.exists() and overwrite and not dummy:
        with out_path.open(encoding="utf-8") as fh:
            existing_rows = max(sum(1 for _ in fh) - 1, 0)
        if existing_rows > 1000:
            raise SystemExit(
                f"Refusing to overwrite {out_path} ({existing_rows:,} rows). "
                "This looks like a real manifest; rename or move it first if you "
                "really mean to rebuild it."
            )

    adapter = create_adapter(cfg, dummy=dummy)
    manifest = adapter.build_manifest()
    adapter.save_manifest(out_path)

    summary = adapter.summarize()
    summary_path = manifest_dir / f"{profile}_{suffix}_summary.json"
    save_json(summary, summary_path)
    logger.info("Summary: %s", summary)

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build canonical manifest CSV")
    parser.add_argument("--config", default="configs/experiment_wavedino_npr_gated_balanced.yaml")
    parser.add_argument("--dummy", action="store_true", help="Generate dummy data")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing manifest")
    args, overrides = parser.parse_known_args()

    out = build(args.config, dummy=args.dummy, overwrite=args.overwrite,
                overrides=overrides or None)
    print(f"Manifest written to: {out}")


if __name__ == "__main__":
    main()
