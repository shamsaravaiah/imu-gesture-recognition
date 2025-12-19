"""Configuration loader — single source of truth for all settings."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG_PATH = Path(__file__).parents[2] / "config" / "config.yaml"


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load and return the YAML configuration as a nested dict.

    Parameters
    ----------
    path:
        Path to the config YAML file.  Defaults to ``config/config.yaml``
        relative to the project root.
    """
    resolved = Path(path) if path else _DEFAULT_CONFIG_PATH
    if not resolved.exists():
        raise FileNotFoundError(f"Config file not found: {resolved}")

    with resolved.open("r") as fh:
        cfg = yaml.safe_load(fh)

    logger.debug("Loaded config from %s", resolved)
    return cfg


def get_nested(cfg: dict[str, Any], *keys: str, default: Any = None) -> Any:
    """Safely access nested config keys.

    Example
    -------
    >>> get_nested(cfg, "training", "batch_size", default=32)
    """
    node = cfg
    for key in keys:
        if not isinstance(node, dict):
            return default
        node = node.get(key, default)
    return node
