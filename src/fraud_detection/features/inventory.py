"""Generate a train-only feature inventory from validated contracts and EDA profiles."""

from __future__ import annotations

import argparse
import json
import logging
import resource
import time
from collections import Counter
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from fraud_detection.config import load_config
from fraud_detection.eda.access import repository_root, scan_train
from fraud_detection.errors import DataValidationError
from fraud_detection.features.contracts import (
    ENTITY_TYPES,
    FeatureContract,
    load_contract,
    reconcile_training_schema,
)
from fraud_detection.logging import configure_logging
from fraud_detection.splitting.pipeline import sha256

LOGGER = logging.getLogger("fraud_detection.features.inventory")


def training_source(root: Path) -> tuple[pl.LazyFrame, dict[str, Any], str]:
    """Locate and hash only the configured chronological training artifact."""
    try:
        settings = yaml.safe_load((root / "params.yaml").read_text(encoding="utf-8"))
        output_dir = Path(settings["temporal_split"]["output_dir"])
    except (OSError, KeyError, TypeError, yaml.YAMLError) as exc:
        raise DataValidationError(
            "Cannot read temporal split output_dir in params.yaml"
        ) from exc
    if (
        output_dir.is_absolute()
        or ".." in output_dir.parts
        or output_dir.name != "splits"
    ):
        raise DataValidationError(
            "Temporal split output_dir must be a repository-relative splits directory"
        )
    directory = root / output_dir
    train_path = directory / "train.parquet"
    frame = scan_train(train_path)
    try:
        manifest = json.loads(
            (directory / "split_metrics.json").read_text(encoding="utf-8")
        )
        expected = manifest["splits"]["train"]
        expected_hash = expected["sha256"]
        expected_rows = expected["transaction_count"]
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise DataValidationError(
            "Training split manifest is missing or invalid"
        ) from exc
    actual_hash = sha256(train_path)
    if actual_hash != expected_hash:
        raise DataValidationError(
            "Training Parquet SHA-256 does not match split manifest"
        )
    actual_rows = frame.select(pl.len()).collect().item()
    if actual_rows != expected_rows:
        raise DataValidationError(
            f"Training row count {actual_rows} does not match manifest {expected_rows}"
        )
    return frame, manifest, actual_hash


def _profile_rows(
    path: Path, schema: dict[str, Any], train_rows: int
) -> dict[str, dict[str, Any]]:
    """Reconcile Notebook 01's full-column profile with the current train schema."""
    try:
        profile = pl.read_csv(path)
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise DataValidationError(
            f"Cannot read EDA profile {path}; run Notebook 01"
        ) from exc
    required = {"feature", "dtype", "missing_count", "missing_rate", "unique_count"}
    if not required <= set(profile.columns):
        raise DataValidationError(
            f"EDA profile lacks columns {sorted(required - set(profile.columns))}"
        )
    if profile["feature"].n_unique() != profile.height:
        raise DataValidationError("EDA profile contains duplicate column names")
    rows = {row["feature"]: row for row in profile.iter_rows(named=True)}
    if set(rows) != set(schema):
        raise DataValidationError(
            "EDA profile does not cover the current training schema"
        )
    for name, dtype in schema.items():
        row = rows[name]
        missing = row["missing_count"]
        unique = row["unique_count"]
        if (
            row["dtype"] != str(dtype)
            or not (0 <= missing <= train_rows)
            or not (1 <= unique <= train_rows)
        ):
            raise DataValidationError(f"EDA profile type/count mismatch for {name}")
        if abs(row["missing_rate"] - missing / train_rows) > 1e-9:
            raise DataValidationError(f"EDA profile missing rate mismatch for {name}")
    return rows


def _entity_rows(path: Path) -> dict[str, dict[str, Any]]:
    """Read Notebook 08's typed-entity evidence without building graph state."""
    try:
        frame = pl.read_csv(path)
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise DataValidationError(
            f"Cannot read entity profile {path}; run Notebook 08"
        ) from exc
    required = {
        "feature",
        "unique_entities",
        "singletons",
        "maximum_degree",
        "missing_pct",
    }
    if (
        not required <= set(frame.columns)
        or frame["feature"].n_unique() != frame.height
    ):
        raise DataValidationError("Entity profile schema or keys are invalid")
    rows = {row["feature"]: row for row in frame.iter_rows(named=True)}
    if set(rows) != set(ENTITY_TYPES):
        raise DataValidationError("Entity profile must contain all 14 proposed types")
    return rows


def build_inventory(
    definitions: list[FeatureContract],
    schema: dict[str, Any],
    profile: dict[str, dict[str, Any]],
    entities: dict[str, dict[str, Any]],
    train_rows: int,
) -> pl.DataFrame:
    """Join one validated contract to each source column in schema order."""
    reconcile_training_schema(definitions, schema)
    by_name = {item.name: item for item in definitions}
    records: list[dict[str, Any]] = []
    for name, dtype in schema.items():
        definition = by_name[name]
        observed = profile[name]
        missing = int(observed["missing_count"])
        # Notebook 01's unique_count includes one null category when missing.
        cardinality = int(observed["unique_count"]) - int(missing > 0)
        entity = entities.get(name)
        if entity is not None:
            if cardinality != entity["unique_entities"]:
                raise DataValidationError(
                    f"Notebook 01/08 entity cardinality differs for {name}"
                )
            if abs(100 * missing / train_rows - entity["missing_pct"]) > 1e-7:
                raise DataValidationError(
                    f"Notebook 01/08 missingness differs for {name}"
                )
        records.append(
            {
                "feature_name": name,
                "source_column": name,
                "source_columns": list(definition.source_columns),
                "storage_dtype": str(dtype),
                "semantic_roles": list(definition.semantic_roles),
                "feature_kind": definition.feature_kind,
                "training_missing_count": missing,
                "training_missing_pct": 100 * missing / train_rows,
                "training_cardinality": cardinality,
                "prediction_time_availability": definition.prediction_time_availability,
                "availability_evidence": definition.availability_evidence,
                "proposed_model_applicability": list(definition.applicable_models),
                "transformation_candidate": definition.transformation_candidate,
                "missing_value_policy_candidate": (
                    definition.missing_value_policy_candidate
                ),
                "unknown_value_policy_candidate": (
                    definition.unknown_value_policy_candidate
                ),
                "leakage_risk": definition.leakage_risk,
                "decision_status": definition.decision_status,
                "technical_justification": definition.decision_justification,
                "required_validation": list(definition.required_validation),
                "approval_reference": definition.approval_reference,
                "entity_type": definition.entity_type,
                "entity_interpretation": definition.entity_interpretation,
                "entity_risk_evidence": (
                    f"max_degree={entity['maximum_degree']}; "
                    f"singletons={entity['singletons']}; "
                    f"missing_pct={entity['missing_pct']:.2f}; "
                    "review hub and sparsity risk"
                    if entity is not None
                    else None
                ),
            }
        )
    return pl.DataFrame(records)


def summarize_inventory(
    inventory: pl.DataFrame, train_hash: str, train_rows: int, expected_columns: int
) -> dict[str, Any]:
    """Count overlapping roles, decisions and proposed model applicability."""
    role_counts: Counter[str] = Counter()
    model_counts: Counter[str] = Counter()
    for roles, models in inventory.select(
        "semantic_roles", "proposed_model_applicability"
    ).iter_rows():
        role_counts.update(roles)
        model_counts.update(models)
    semantic_unknown = inventory.filter(
        pl.col("semantic_roles").list.contains("unknown")
    )["feature_name"].to_list()
    availability_unknown = inventory.filter(
        pl.col("prediction_time_availability") == "unknown"
    )["feature_name"].to_list()
    return {
        "training_sha256": train_hash,
        "training_transactions": train_rows,
        "total_source_columns": inventory.height,
        "inventory_coverage": {
            "covered": inventory.height,
            "expected": expected_columns,
            "fraction": inventory.height / expected_columns,
        },
        "semantic_role_counts_overlap": dict(sorted(role_counts.items())),
        "decision_status_counts": dict(
            sorted(Counter(inventory["decision_status"]).items())
        ),
        "availability_status_counts": dict(
            sorted(Counter(inventory["prediction_time_availability"]).items())
        ),
        "proposed_model_applicability_counts_overlap": dict(
            sorted(model_counts.items())
        ),
        "unresolved_semantic_classifications": {
            "count": len(semantic_unknown),
            "features": semantic_unknown,
        },
        "unresolved_availability_decisions": {
            "count": len(availability_unknown),
            "features": availability_unknown,
        },
        "graph_entity_fields": inventory.filter(
            pl.col("entity_type").is_not_null()
        ).height,
        "profile_sources": ["01_column_profile.csv", "08_entity_profiles.csv"],
        "role_and_model_counts_may_overlap": True,
    }


def run(root: Path) -> dict[str, Any]:
    """Validate approved inputs and write ignored inventory artifacts."""
    started = time.perf_counter()
    root = root.resolve()
    frame, manifest, train_hash = training_source(root)
    schema = dict(frame.collect_schema())
    train_rows = int(manifest["splits"]["train"]["transaction_count"])
    config = load_config(root / "config/default.yaml")
    reports = root / config["data"]["artifacts_dir"] / "eda"
    definitions = load_contract(root / "configs/features/feature_contract.yaml")
    profile = _profile_rows(reports / "01_column_profile.csv", schema, train_rows)
    entities = _entity_rows(reports / "08_entity_profiles.csv")
    inventory = build_inventory(definitions, schema, profile, entities, train_rows)
    summary = summarize_inventory(inventory, train_hash, train_rows, len(schema))
    summary["execution_seconds"] = round(time.perf_counter() - started, 3)
    summary["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    output = root / config["data"]["artifacts_dir"] / "feature_engineering"
    output.mkdir(parents=True, exist_ok=True)
    inventory.write_parquet(output / "feature_inventory.parquet")
    (output / "feature_inventory_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    unresolved = inventory.filter(
        (pl.col("decision_status") == "unresolved")
        | (pl.col("prediction_time_availability") == "unknown")
        | pl.col("semantic_roles").list.contains("unknown")
    ).select(
        "feature_name",
        "decision_status",
        "prediction_time_availability",
        "availability_evidence",
        "technical_justification",
    )
    unresolved.write_csv(output / "unresolved_features.csv")
    LOGGER.info("Wrote %s feature definitions to %s", inventory.height, output)
    return summary


def main() -> None:
    """Run the inventory from a repository working directory."""
    parser = argparse.ArgumentParser(
        description="Generate the train-only feature inventory"
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    configure_logging()
    root = repository_root(args.repo_root)
    print(json.dumps(run(root), indent=2))


if __name__ == "__main__":
    main()
