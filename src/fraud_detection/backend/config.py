"""Environment configuration and experimental serving availability checks."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from fraud_detection.models.phase9a_standalone import FEATURES


@dataclass(frozen=True)
class Settings:
    """Secrets are supplied through the environment and excluded from repr."""

    database_url: str = field(repr=False)
    api_key: str = field(repr=False)
    bundle: Path = Path("artifacts/phase14/e4_inference_bundle.zip")
    availability: Path = Path("configs/api/feature_availability.yaml")
    model_version: str = "E4_Experimental_Candidate/2"
    neo4j_uri: str = "bolt://127.0.0.1:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = field(default="", repr=False)
    neo4j_database: str = "neo4j"
    inference_mode: str = "e4"
    max_body_bytes: int = 1_048_576
    max_batch_size: int = 256
    sync_interval_seconds: float = 5.0

    @classmethod
    def from_env(cls) -> Settings:
        """Fail startup on missing credentials or unsupported deployment mode."""
        mode = os.getenv("FRAUD_INFERENCE_MODE", "e4")
        if mode not in {"e4", "synthetic"}:
            raise ValueError("FRAUD_INFERENCE_MODE must be e4 or synthetic")
        database_url = os.environ["FRAUD_DATABASE_URL"]
        key = os.environ["FRAUD_API_KEY"]
        if not database_url.startswith("postgresql+psycopg://") or len(key) < 32:
            raise ValueError(
                "Use PostgreSQL+psycopg and an API key of at least 32 characters"
            )
        password = os.environ["FRAUD_NEO4J_PASSWORD"]
        if not password:
            raise ValueError("FRAUD_NEO4J_PASSWORD must be configured")
        return cls(
            database_url=database_url,
            inference_mode=mode,
            api_key=key,
            bundle=Path(os.getenv("FRAUD_MODEL_BUNDLE", str(cls.bundle))),
            availability=Path(
                os.getenv("FRAUD_FEATURE_AVAILABILITY", str(cls.availability))
            ),
            model_version=os.getenv("FRAUD_MODEL_VERSION", cls.model_version),
            neo4j_uri=os.getenv("FRAUD_NEO4J_URI", cls.neo4j_uri),
            neo4j_user=os.getenv("FRAUD_NEO4J_USER", cls.neo4j_user),
            neo4j_password=password,
            neo4j_database=os.getenv("FRAUD_NEO4J_DATABASE", cls.neo4j_database),
        )


def validate_availability(path: Path, entity_columns: dict[str, str]) -> dict:
    """Check the explicit synthetic serving declaration against frozen source fields."""
    document = yaml.safe_load(path.read_text())
    required = {
        "TransactionID",
        "TransactionDT",
        "TransactionAmt",
        "identity_available",
        "ProductCD",
        "C1",
        "D1",
        "V13",
        "DeviceType",
        *entity_columns.values(),
    }
    if (
        document.get("version") != 1
        or document.get("status") != "experimental_portfolio_only"
        or document.get("evidence") != "synthetic_producer_contract_only"
        or document.get("feature_order") != list(FEATURES)
        or set(document.get("observable_source_columns", [])) != required
    ):
        raise ValueError(
            "Serving availability declaration differs from frozen contract"
        )
    return document
