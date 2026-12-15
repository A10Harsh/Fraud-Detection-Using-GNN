"""Load and validate centralized project configuration."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


class ConfigurationError(ValueError):
    """Raised when configuration is missing or invalid."""


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a YAML mapping from an explicit path or FRAUD_CONFIG_PATH."""
    config_path = Path(path or os.getenv("FRAUD_CONFIG_PATH", "config/default.yaml"))
    try:
        with config_path.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"Cannot load configuration: {config_path}") from exc
    if not isinstance(config, dict):
        raise ConfigurationError("Configuration root must be a mapping")
    required = {"project", "logging", "data", "split", "models"}
    if missing := required - config.keys():
        raise ConfigurationError(f"Missing configuration sections: {sorted(missing)}")
    if not all(isinstance(config[key], dict) for key in required):
        raise ConfigurationError("Configuration sections must be mappings")
    return config
