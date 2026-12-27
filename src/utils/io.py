"""File I/O helpers: directory management, config snapshots, hashing, JSON/CSV."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if it does not exist. Return the Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(data: Any, path: str | Path, indent: int = 2) -> None:
    """Serialize data to a JSON file, creating parent directories as needed."""
    p = Path(path)
    ensure_dir(p.parent)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False, default=str)


def load_json(path: str | Path) -> Any:
    """Load and return a JSON file."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_csv(df: pd.DataFrame, path: str | Path, index: bool = False) -> None:
    """Save a DataFrame to CSV, creating parent directories as needed."""
    p = Path(path)
    ensure_dir(p.parent)
    df.to_csv(p, index=index)


def save_config_snapshot(cfg: Any, output_dir: str | Path) -> Path:
    """Persist a config snapshot as JSON for experiment reproducibility."""
    dest = Path(output_dir) / "config_snapshot.json"
    data = dict(cfg) if hasattr(cfg, "keys") else cfg
    save_json(data, dest)
    return dest


def file_hash(path: str | Path, algorithm: str = "md5") -> str:
    """Compute a hex digest of a file's contents."""
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_hash(manifest_path: str | Path) -> str:
    """Return a stable hash of a manifest CSV (ignores row order via sorting)."""
    df = pd.read_csv(manifest_path)
    df = df.sort_values(by=df.columns.tolist()).reset_index(drop=True)
    content = df.to_csv(index=False).encode("utf-8")
    return hashlib.md5(content).hexdigest()


def safe_copy(src: str | Path, dst: str | Path) -> Path:
    """Copy src to dst, creating parent directories. Return dst path."""
    dst = Path(dst)
    ensure_dir(dst.parent)
    shutil.copy2(src, dst)
    return dst
