"""Config loading and path helpers for SurgeChat v0."""
from __future__ import annotations

import copy
import json
from pathlib import Path

PRODUCT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PRODUCT_ROOT / "config" / "default.json"


def default_config() -> dict:
    """Return a deep copy of the shipped default configuration."""
    return copy.deepcopy(json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")))


def deep_update(base: dict, upd: dict) -> dict:
    """Recursively update ``base`` in place with ``upd`` and return it."""
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    """Load default config, optionally overlay a JSON file and explicit overrides."""
    cfg = default_config()
    if path:
        custom = json.loads(Path(path).read_text(encoding="utf-8"))
        deep_update(cfg, custom)
    if overrides:
        deep_update(cfg, overrides)
    return cfg


def resolve_path(root: str | Path, p: str | Path) -> Path:
    """Resolve a possibly-relative path against the product root."""
    pp = Path(p)
    return pp if pp.is_absolute() else (Path(root) / pp)


def ensure_parent(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
