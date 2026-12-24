"""Build and verify DVC-managed Phase 6B node artifacts from training only."""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import polars as pl

from fraud_detection.eda.access import repository_root
from fraud_detection.features.inventory import training_source
from fraud_detection.graph.architecture import (
    EntitySource,
    GraphArchitecture,
    load_graph_architecture,
)
from fraud_detection.graph.nodes import (
    EntityVocabulary,
    NodeConstructionError,
    fit_entity_vocabulary,
    index_transactions,
    validate_feature_alignment,
)
from fraud_detection.splitting.pipeline import sha256


def _feature_sources(
    root: Path,
    architecture: GraphArchitecture,
    transactions: pl.DataFrame,
    train_hash: str,
) -> dict[str, dict[str, Any]]:
    """Validate existing graph matrices and record row-position alignment."""
    directory = root / "artifacts/feature_engineering/model_features"
    ids_path = directory / "transaction_ids.parquet"
    ids = pl.read_parquet(ids_path)["TransactionID"]
    result: dict[str, dict[str, Any]] = {}
    for variant in ("initial", "expanded"):
        name = f"hgnn_{variant}"
        matrix_path = directory / f"{name}.parquet"
        schema_path = directory / f"{name}_schema.json"
        alias_path = directory / f"agaep_hgnn_{variant}_schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        alias = json.loads(alias_path.read_text(encoding="utf-8"))
        matrix = pl.read_parquet(matrix_path)
        expected = architecture.transaction_vectors[name]
        validate_feature_alignment(transactions, ids, matrix, expected)
        if (
            schema["training_sha256"] != train_hash
            or schema["rows"] != transactions.height
            or schema["feature_names"] != list(expected)
            or schema["alignment_sha256"] != sha256(ids_path)
            or schema["matrix_sha256"] != sha256(matrix_path)
            or alias["feature_names"] != list(expected)
            or alias["alignment_sha256"] != schema["alignment_sha256"]
            or alias["matrix_sha256"] != schema["matrix_sha256"]
        ):
            raise NodeConstructionError(f"{name}: feature artifact provenance changed")
        result[variant] = {
            "dimensions": len(expected),
            "feature_names": list(expected),
            "matrix_path": str(matrix_path.relative_to(root)),
            "matrix_sha256": schema["matrix_sha256"],
            "alignment_path": str(ids_path.relative_to(root)),
            "alignment_sha256": schema["alignment_sha256"],
            "row_index_equals_node_index": True,
            "models": ["hgnn", "agaep_hgnn"],
        }
    return result


def _record(path: Path, root: Path) -> dict[str, Any]:
    return {
        "path": str(path.relative_to(root)),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
    }


def build_node_artifacts(root: Path, output_dir: Path | None = None) -> dict[str, Any]:
    """Fit all typed vocabularies on the verified chronological training split."""
    started = time.perf_counter()
    architecture = load_graph_architecture(root)
    source, split_manifest, train_hash = training_source(root)
    required = ["TransactionID", "TransactionDT", "isFraud"]
    metadata = source.select(required).collect()
    transactions, labels = index_transactions(metadata)
    if transactions.height != split_manifest["splits"]["train"]["transaction_count"]:
        raise NodeConstructionError(
            "Transaction count changed after training validation"
        )
    features = _feature_sources(root, architecture, transactions, train_hash)
    destination = output_dir or root / "artifacts/graph/nodes"
    destination.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, Any]] = {}
    transaction_path = destination / "transactions.parquet"
    label_path = destination / "labels.parquet"
    transactions.write_parquet(transaction_path)
    labels.write_parquet(label_path)
    files["transactions"] = _record(transaction_path, root)
    files["labels"] = _record(label_path, root)
    entity_counts: dict[str, dict[str, Any]] = {}
    vocabulary_dir = destination / "vocabularies"
    vocabulary_dir.mkdir(exist_ok=True)
    for entity in architecture.entities:
        values = source.select(entity.source_column).collect()[entity.source_column]
        vocabulary, missing = fit_entity_vocabulary(values, entity)
        path = vocabulary_dir / f"{entity.node_type}.parquet"
        vocabulary.to_frame().write_parquet(path)
        files[entity.node_type] = _record(path, root)
        entity_counts[entity.node_type] = {
            "source_column": entity.source_column,
            "nodes": len(vocabulary.indices),
            "missing_rows": missing,
            "observed_rows": len(values) - missing,
        }
    if sha256(root / "data/splits/train.parquet") != train_hash:
        raise NodeConstructionError("Training split changed during node construction")
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "experimental_offline",
        "training_sha256": train_hash,
        "architecture_sha256": sha256(root / "configs/graph/architecture.yaml"),
        "transaction_nodes": transactions.height,
        "transaction_order": ["TransactionDT", "TransactionID"],
        "labels_separate": True,
        "entity_counts": entity_counts,
        "total_entity_nodes": sum(item["nodes"] for item in entity_counts.values()),
        "features": features,
        "files": files,
    }
    manifest_path = destination / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    verify_node_artifacts(root, manifest_path)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    runtime = {
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
        "artifact_bytes": sum(item["bytes"] for item in files.values())
        + manifest_path.stat().st_size,
    }
    (destination.parent / "node_run.json").write_text(
        json.dumps(runtime, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def verify_node_artifacts(root: Path, manifest_path: Path) -> dict[str, Any]:
    """Reject missing, modified or misaligned serialized node outputs."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["schema_version"] != 1 or len(manifest["entity_counts"]) != 14:
        raise NodeConstructionError("Node artifact manifest schema changed")
    if (
        sha256(root / "data/splits/train.parquet") != manifest["training_sha256"]
        or sha256(root / "configs/graph/architecture.yaml")
        != manifest["architecture_sha256"]
    ):
        raise NodeConstructionError("Node artifact source checksum changed")
    for item in manifest["files"].values():
        path = root / item["path"]
        if sha256(path) != item["sha256"] or path.stat().st_size != item["bytes"]:
            raise NodeConstructionError(f"Node artifact checksum changed: {path}")
    transactions = pl.read_parquet(root / manifest["files"]["transactions"]["path"])
    labels = pl.read_parquet(root / manifest["files"]["labels"]["path"])
    if (
        transactions.height != manifest["transaction_nodes"]
        or labels.height != transactions.height
        or transactions["node_index"].to_list() != list(range(transactions.height))
        or not labels["node_index"].equals(transactions["node_index"])
    ):
        raise NodeConstructionError("Transaction indices or label alignment changed")
    for name, counts in manifest["entity_counts"].items():
        vocab = pl.read_parquet(root / manifest["files"][name]["path"])
        if (
            vocab.columns != ["node_index", "normalized_token"]
            or vocab.height != counts["nodes"]
            or vocab["node_index"].to_list() != list(range(vocab.height))
            or vocab["normalized_token"].null_count()
            or vocab["normalized_token"].n_unique() != vocab.height
            or vocab["normalized_token"].to_list()
            != sorted(vocab["normalized_token"].to_list())
            or counts["observed_rows"] + counts["missing_rows"] != transactions.height
        ):
            raise NodeConstructionError(f"{name}: vocabulary contract changed")
    for variant, item in manifest["features"].items():
        if variant not in {"initial", "expanded"}:
            raise NodeConstructionError("Unexpected graph feature variant")
        matrix_path = root / item["matrix_path"]
        if sha256(matrix_path) != item["matrix_sha256"]:
            raise NodeConstructionError("Graph feature matrix checksum changed")
        ids = pl.read_parquet(root / item["alignment_path"])["TransactionID"]
        if sha256(root / item["alignment_path"]) != item["alignment_sha256"]:
            raise NodeConstructionError("Feature alignment checksum changed")
        validate_feature_alignment(
            transactions,
            ids,
            pl.read_parquet(matrix_path),
            tuple(item["feature_names"]),
        )
    return manifest


def load_entity_vocabulary(
    root: Path, manifest_path: Path, entity: EntitySource
) -> EntityVocabulary:
    """Load one verified train-fitted namespace for later frozen lookups."""
    manifest = verify_node_artifacts(root, manifest_path)
    counts = manifest["entity_counts"].get(entity.node_type)
    if counts is None or counts["source_column"] != entity.source_column:
        raise NodeConstructionError(
            "Requested entity source differs from fitted vocabulary"
        )
    frame = pl.read_parquet(root / manifest["files"][entity.node_type]["path"])
    return EntityVocabulary(
        entity,
        dict(zip(frame["normalized_token"], frame["node_index"], strict=True)),
    )


def main() -> None:
    root = repository_root(Path.cwd())
    manifest = build_node_artifacts(root)
    print(
        f"Built {manifest['transaction_nodes']} transaction nodes and "
        f"{manifest['total_entity_nodes']} typed entity nodes"
    )


if __name__ == "__main__":
    main()
