"""Canonical manifest schema, validation, and integrity checks."""

from __future__ import annotations

from typing import Optional

import pandas as pd


REQUIRED_COLUMNS: list[str] = [
    "sample_id",
    "dataset_name",
    "dataset_profile",
    "adapter_name",
    "identity_id",
    "split_group_id",
    "video_id",
    "frame_idx",
    "original_path",
    "rgb_path",
    "fft_path",
    "label_live_attack",
    "label_domain",
    "split",
    "is_sampled",
]

OPTIONAL_COLUMNS: list[str] = [
    "parent_video_id",
    "source_identity_id",
    "target_identity_id",
    "original_dataset_split",
    "official_split",
    "protocol",
    "label_attack_type",
    "label_l1",
    "label_l2",
    "label_l3",
    "attack_name",
    "attack_family",
    "attack_subtype",
    "demographic_group",
    "capture_device_id",
    "session_id",
    "compression_level",
    "mask_path",
    "landmark_path",
    "preprocess_version",
    "crop_version",
    "notes",
]

CANONICAL_COLUMNS: list[str] = REQUIRED_COLUMNS + OPTIONAL_COLUMNS

VALID_LABEL_LIVE_ATTACK: set[int] = {0, 1}
VALID_LABEL_DOMAIN: set[int] = {0, 1, 2, -100}
VALID_SPLITS: set[str] = {"train", "val", "test", "devel"}


def fill_missing_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add all optional columns with sensible defaults if absent."""
    df = df.copy()
    defaults: dict[str, object] = {
        "parent_video_id": "",
        "source_identity_id": "",
        "target_identity_id": "",
        "original_dataset_split": "",
        "official_split": "",
        "protocol": "",
        "label_attack_type": -100,
        "label_l1": -100,
        "label_l2": -100,
        "label_l3": -100,
        "attack_name": "unknown",
        "attack_family": "unknown",
        "attack_subtype": "unknown",
        "demographic_group": "unknown",
        "capture_device_id": "",
        "session_id": "",
        "compression_level": -1,
        "mask_path": "",
        "landmark_path": "",
        "preprocess_version": "v1",
        "crop_version": "v1",
        "notes": "",
    }
    for col, default in defaults.items():
        if col not in df.columns:
            df[col] = default
    return df


def validate_manifest(df: pd.DataFrame) -> None:
    """Validate required columns and label value ranges."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Manifest is missing required columns: {missing}. "
            "Run fill_missing_columns() first for optional columns, "
            "or check your adapter's build_manifest() output."
        )

    invalid_la = df[~df["label_live_attack"].isin(VALID_LABEL_LIVE_ATTACK)]
    if not invalid_la.empty:
        raise ValueError(
            f"label_live_attack contains invalid values (must be 0 or 1).\n"
            f"Rows: {invalid_la.index.tolist()[:5]}"
        )

    invalid_ld = df[~df["label_domain"].isin(VALID_LABEL_DOMAIN)]
    if not invalid_ld.empty:
        raise ValueError(
            f"label_domain contains invalid values (must be 0, 1, 2, or -100).\n"
            f"Rows: {invalid_ld.index.tolist()[:5]}"
        )


def normalize_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Cast label columns to int and fill NaN with -100."""
    df = df.copy()
    int_cols = [
        "label_live_attack", "label_domain",
        "label_attack_type", "label_l1", "label_l2", "label_l3",
    ]
    for col in int_cols:
        if col in df.columns:
            df[col] = df[col].fillna(-100).astype(int)
    return df


def check_label_consistency(df: pd.DataFrame) -> None:
    """Verify that live samples (label_live_attack=0) have domain in {0, -100}."""
    live = df[df["label_live_attack"] == 0]
    bad_live = live[~live["label_domain"].isin({0, -100})]
    if not bad_live.empty:
        raise ValueError(
            f"{len(bad_live)} live samples have non-live domain labels. "
            "Check PublicUADAdapter.map_labels()."
        )

    attack = df[df["label_live_attack"] == 1]
    bad_attack = attack[~attack["label_domain"].isin({1, 2, -100})]
    if not bad_attack.empty:
        raise ValueError(
            f"{len(bad_attack)} attack samples have live domain label (0). "
            "Check PublicUADAdapter.map_labels()."
        )


def check_identity_leakage(df: pd.DataFrame, split_keys: Optional[list[str]] = None) -> None:
    """Detect identity IDs that appear in more than one split."""
    if split_keys is None:
        split_keys = ["split"]

    known = df[df["identity_id"].notna() & (df["identity_id"] != "")]

    identity_splits = known.groupby("identity_id")["split"].nunique()
    leaking = identity_splits[identity_splits > 1]
    if not leaking.empty:
        raise ValueError(
            f"{len(leaking)} identities appear in multiple splits (potential leakage). "
            f"Sample IDs: {leaking.index.tolist()[:10]}"
        )


def summarize_manifest(df: pd.DataFrame) -> dict:
    """Return a summary dict of key manifest statistics."""
    summary: dict = {
        "total_samples": len(df),
        "splits": df["split"].value_counts().to_dict(),
        "label_live_attack": df["label_live_attack"].value_counts().to_dict(),
        "label_domain": df["label_domain"].value_counts().to_dict() if "label_domain" in df.columns else {},
        "datasets": df["dataset_name"].value_counts().to_dict() if "dataset_name" in df.columns else {},
    }
    return summary
