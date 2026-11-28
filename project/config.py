"""YAML experiment configs with `base:` inheritance and `key=value` CLI overrides (ours)."""

import os
from types import SimpleNamespace
from typing import Iterable, Optional

import yaml

from project import REPO_ROOT


def _load_yaml(path: str) -> dict:
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    base = data.pop("base", None)
    if base:
        merged = _load_yaml(os.path.join(os.path.dirname(path), base))
        merged.update(data)
        return merged
    return data


def load_config(path: str, overrides: Optional[Iterable[str]] = None) -> SimpleNamespace:
    """Load a config; ``overrides`` are 'key=value' strings parsed as YAML values."""
    cfg = _load_yaml(path)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got '{item}'")
        key, value = item.split("=", 1)
        if key not in cfg:
            raise ValueError(f"Unknown config key '{key}'. Known: {sorted(cfg)}")
        cfg[key] = yaml.safe_load(value)
    cfg["exp_name"] = cfg.get("exp_name") or f"{cfg['model']}_{cfg['branch']}"
    cfg["config_path"] = os.path.abspath(path)
    return SimpleNamespace(**cfg)


def resolve(path: str) -> str:
    """Relative paths in configs are relative to the repo root."""
    return path if os.path.isabs(path) else os.path.join(REPO_ROOT, path)


def exp_dir(cfg: SimpleNamespace, exp_name: Optional[str] = None) -> str:
    return os.path.join(resolve(cfg.runs_root), exp_name or cfg.exp_name)


def dataset_root(cfg: SimpleNamespace, branch: Optional[str] = None) -> str:
    return os.path.join(resolve(cfg.feature_root), branch or cfg.branch)
