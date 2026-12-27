"""Config loader with deep-merge, CLI override, and dot-access support."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import yaml


class DotDict(dict):
    """Dict subclass that supports attribute-style dot access."""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError:
            raise AttributeError(f"Config key '{key}' not found") from None
        if isinstance(value, dict) and not isinstance(value, DotDict):
            self[key] = DotDict(value)
        return self[key]

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def get_nested(self, dotted_key: str, default: Any = None) -> Any:
        """Retrieve a value using a dotted key string, e.g. 'model.name'."""
        parts = dotted_key.split(".")
        node: Any = self
        for part in parts:
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def to_plain_dict(self) -> dict:
        """Recursively convert this DotDict (and nested DotDicts) to plain dicts."""
        result = {}
        for k, v in self.items():
            result[k] = v.to_plain_dict() if isinstance(v, DotDict) else v
        return result

    def set_nested(self, dotted_key: str, value: Any) -> None:
        """Set a value at a dotted key path, creating intermediate dicts."""
        parts = dotted_key.split(".")
        node: Any = self
        for part in parts[:-1]:
            if part not in node or not isinstance(node[part], dict):
                node[part] = DotDict()
            node = node[part]
        node[parts[-1]] = value


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base without mutating either argument."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _parse_cli_value(raw: str) -> Any:
    """Convert a CLI string value to int, float, bool, or str."""
    if raw.lower() == "true":
        return True
    if raw.lower() == "false":
        return False
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw


def load_config(
    base_path: str | Path = "configs/base.yaml",
    experiment_path: str | Path | None = None,
    overrides: list[str] | None = None,
) -> DotDict:
    """Load and merge config files, then apply CLI overrides."""
    base_path = Path(base_path)
    if not base_path.exists():
        raise FileNotFoundError(f"Base config not found: {base_path}")

    with open(base_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    if experiment_path is not None:
        exp_path = Path(experiment_path)
        if not exp_path.exists():
            raise FileNotFoundError(f"Experiment config not found: {exp_path}")
        with open(exp_path, encoding="utf-8") as f:
            exp_cfg = yaml.safe_load(f) or {}
        cfg = _deep_merge(cfg, exp_cfg)

    dot_cfg = DotDict(cfg)

    for override in overrides or []:
        if "=" not in override:
            raise ValueError(
                f"Invalid CLI override '{override}'. Expected format: key.subkey=value"
            )
        raw_key, raw_val = override.split("=", 1)
        if dot_cfg.get_nested(raw_key) is None:
            top = raw_key.split(".")[0]
            if top not in dot_cfg:
                raise ValueError(
                    f"CLI override '{raw_key}' references unknown top-level key '{top}'. "
                    f"Available keys: {list(dot_cfg.keys())}"
                )
        dot_cfg.set_nested(raw_key, _parse_cli_value(raw_val))

    return dot_cfg


def config_from_argv(
    base_path: str = "configs/base.yaml",
    experiment_path: str | None = None,
) -> DotDict:
    """Load config using sys.argv for CLI overrides (key=value pairs after flags)."""
    overrides = [a for a in sys.argv[1:] if "=" in a and not a.startswith("--")]
    return load_config(base_path, experiment_path, overrides)
