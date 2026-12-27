"""PyTorch Dataset for canonical manifest-based UAD experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.datasets.dummy_data import make_dummy_rgb, make_dummy_fft
from src.utils.logger import get_logger

logger = get_logger(__name__)

MissingPolicy = str


class UADDataset(Dataset):
    """Dataset that reads (rgb, fft) image pairs from a canonical manifest."""

    def __init__(
        self,
        manifest: pd.DataFrame | str | Path,
        split: Optional[str] = None,
        input_mode: str = "rgb_fft",
        rgb_transform: Optional[Callable] = None,
        fft_transform: Optional[Callable] = None,
        missing_policy: MissingPolicy = "raise",
        filter_datasets: Optional[list[str]] = None,
        filter_domains: Optional[list[int]] = None,
        filter_protocols: Optional[list[str]] = None,
    ) -> None:
        if isinstance(manifest, (str, Path)):
            manifest = pd.read_csv(manifest)

        df = manifest.copy()
        if split is not None:
            df = df[df["split"] == split]
        if filter_datasets:
            df = df[df["dataset_name"].isin(filter_datasets)]
        if filter_domains:
            df = df[df["label_domain"].isin(filter_domains)]
        if filter_protocols and "protocol" in df.columns:
            df = df[df["protocol"].isin(filter_protocols)]

        self.df = df.reset_index(drop=True)
        self.input_mode = input_mode
        self.rgb_transform = rgb_transform
        self.fft_transform = fft_transform
        self.missing_policy = missing_policy

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        result: dict = {
            "label": torch.tensor(int(row["label_live_attack"]), dtype=torch.long),
            "domain": torch.tensor(int(row.get("label_domain", -100)), dtype=torch.long),
            "attack_type": torch.tensor(int(row.get("label_attack_type", -100)), dtype=torch.long),
            "sample_id": str(row["sample_id"]),
            "dataset_name": str(row.get("dataset_name", "")),
            "split": str(row.get("split", "")),
        }

        if self.input_mode in ("rgb", "rgb_fft"):
            result["rgb"] = self._load_image(row["rgb_path"], self.rgb_transform, "rgb")
        if self.input_mode in ("fft", "rgb_fft"):
            result["fft"] = self._load_image(row["fft_path"], self.fft_transform, "fft")

        return result

    def _load_image(self, path: str, transform: Optional[Callable], mode: str) -> torch.Tensor:
        p = Path(path)
        if not p.exists():
            if self.missing_policy == "raise":
                raise FileNotFoundError(
                    f"Image not found: {p}. "
                    "Run preprocess_from_manifest.py first, or set missing_policy='dummy'."
                )
            elif self.missing_policy == "dummy":
                if mode == "fft":
                    make_dummy_fft(p)
                else:
                    make_dummy_rgb(p)
            else:
                logger.warning("Skipping missing image: %s", p)
                return torch.zeros(3, 224, 224)

        img = Image.open(p).convert("RGB")
        if transform is not None:
            return transform(img)
        import torchvision.transforms.functional as F
        return F.to_tensor(img)
