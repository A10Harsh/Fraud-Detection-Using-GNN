"""Phase 1 configuration and environment smoke tests."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from fraud_detection.config import ConfigurationError, load_config
from fraud_detection.logging import JsonFormatter, configure_logging


def test_default_config_loads() -> None:
    config = load_config(Path(__file__).resolve().parents[1] / "config/default.yaml")
    assert config["split"]["strategy"] == "temporal"
    assert config["models"]["candidates"] == ["xgboost", "hgnn", "agaep_hgnn"]


def test_config_rejects_invalid_root(tmp_path: Path) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text("- invalid\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="root must be a mapping"):
        load_config(path)


def test_environment_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "project: {}\nlogging: {}\ndata: {}\nsplit: {}\nmodels: {}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("FRAUD_CONFIG_PATH", str(path))
    assert load_config()["project"] == {}


def test_json_logging(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO")
    logging.getLogger("fraud_detection.smoke").info("ready")
    payload = json.loads(capsys.readouterr().out)
    assert payload["message"] == "ready"
    assert payload["level"] == "INFO"
    assert payload["timestamp"]
    assert isinstance(JsonFormatter(), logging.Formatter)


def test_invalid_log_level() -> None:
    with pytest.raises(ValueError, match="Invalid log level"):
        configure_logging("NOT_A_LEVEL")
