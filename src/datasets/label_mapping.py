"""Label mapping utilities: load YAML label maps and apply to manifest DataFrames."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def load_label_map(yaml_path: str | Path) -> dict[str, Any]:
    """Load a label map YAML file."""
    p = Path(yaml_path)
    if not p.exists():
        raise FileNotFoundError(f"Label map not found: {p}")
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_public_proxy_domain(df: pd.DataFrame, label_map: dict) -> pd.DataFrame:
    """Fill label_domain using dataset_name and the public proxy label map."""
    df = df.copy()
    datasets_map = label_map.get("datasets", {})
    domain_names = label_map.get("domain", {})
    domain_str_to_int = {v: k for k, v in {
        "live": 0, "physical": 1, "digital": 2, "unknown": -100
    }.items()}
    name_to_int = {"live": 0, "physical": 1, "digital": 2, "unknown": -100}

    def _get_domain(dataset_name: str, is_live: int, current_domain: int) -> int:
        if is_live == 0:
            return 0
        info = datasets_map.get(dataset_name)
        if info is None:
            return -100
        ds_domain = info.get("domain", "unknown")
        if ds_domain == "mixed":
            return current_domain if current_domain in (0, 1, 2) else -100
        return name_to_int.get(ds_domain, -100)

    current = df["label_domain"] if "label_domain" in df.columns else -100
    df["label_domain"] = df.apply(
        lambda r: _get_domain(
            r["dataset_name"],
            r["label_live_attack"],
            r["label_domain"] if "label_domain" in df.columns else -100,
        ),
        axis=1,
    )
    return df


def apply_public_proxy_attack_family(df: pd.DataFrame, label_map: dict) -> pd.DataFrame:
    """Fill attack_family using dataset_name from the public proxy label map."""
    df = df.copy()
    datasets_map = label_map.get("datasets", {})

    def _get_family(row: pd.Series) -> str:
        if row["label_live_attack"] == 0:
            return "live"
        info = datasets_map.get(row["dataset_name"])
        if info is None:
            return "unknown"
        families = info.get("attack_families", ["unknown"])
        return families[0] if families else "unknown"

    if "attack_family" not in df.columns:
        df["attack_family"] = df.apply(_get_family, axis=1)

    return df


def apply_uniattack_plus_mapping(df: pd.DataFrame, label_map: dict) -> pd.DataFrame:
    """Placeholder for UniAttackData+ label mapping."""
    warnings.warn(
        "UniAttackData+ label mapping is a placeholder. "
        "Implement after acquiring the official dataset and confirming "
        "the annotation format. See project-4(UniAttackData+).md.",
        stacklevel=2,
    )
    return df
