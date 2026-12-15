"""Structured JSON logging without logging sensitive event payloads."""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import UTC, datetime
from typing import Any


class JsonFormatter(logging.Formatter):
    """Format standard log fields as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str | None = None) -> None:
    """Configure the application root logger for structured stdout output."""
    selected = (level or os.getenv("FRAUD_LOG_LEVEL", "INFO")).upper()
    if selected not in logging.getLevelNamesMapping():
        raise ValueError(f"Invalid log level: {selected}")
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger("fraud_detection")
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(selected)
    root.propagate = False
