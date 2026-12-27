"""Abstract base class for all dataset adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.utils.config import DotDict
from src.utils.logger import get_logger

logger = get_logger(__name__)


class BaseAdapter(ABC):
    """Abstract adapter that converts a raw dataset into a canonical manifest."""

    def __init__(self, cfg: DotDict) -> None:
        self.cfg = cfg
        self.manifest: Optional[pd.DataFrame] = None

    @abstractmethod
    def load_annotations(self) -> pd.DataFrame:
        """Parse raw dataset files and return a raw annotation DataFrame."""

    @abstractmethod
    def build_manifest(self) -> pd.DataFrame:
        """Assemble the canonical manifest from raw annotations."""

    @abstractmethod
    def map_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply label map to convert raw dataset labels to canonical integers."""

    def apply_sampling(self, df: pd.DataFrame) -> pd.DataFrame:
        """Sub-sample the manifest according to cfg.dataset.sampling_ratio."""
        ratio = getattr(getattr(self.cfg, "dataset", {}), "sampling_ratio", 1.0)
        df = df.copy()
        df["is_sampled"] = True
        if ratio < 1.0:
            df = df.sample(frac=ratio, random_state=self.cfg.training.seed).copy()
            logger.info("Sampling %.1f%% -> %d samples", ratio * 100, len(df))
        return df

    def validate(self, df: Optional[pd.DataFrame] = None) -> None:
        """Run manifest validation (schema + label consistency)."""
        from src.datasets.manifest_schema import validate_manifest, check_label_consistency

        target = df if df is not None else self.manifest
        if target is None:
            raise RuntimeError("No manifest loaded. Call build_manifest() first.")
        validate_manifest(target)
        check_label_consistency(target)

    def save_manifest(self, path: str | Path) -> None:
        """Write the current manifest to a CSV file."""
        if self.manifest is None:
            raise RuntimeError("No manifest to save. Call build_manifest() first.")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.manifest.to_csv(p, index=False)
        logger.info("Manifest saved -> %s (%d rows)", p, len(self.manifest))

    def summarize(self) -> dict[str, Any]:
        """Return a summary dict of the current manifest."""
        from src.datasets.manifest_schema import summarize_manifest

        if self.manifest is None:
            return {}
        return summarize_manifest(self.manifest)
