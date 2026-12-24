"""Phase 6B synthetic indexing, namespace and artifact contracts."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from fraud_detection.graph.architecture import EntitySource
from fraud_detection.graph.node_pipeline import (
    load_entity_vocabulary,
    verify_node_artifacts,
)
from fraud_detection.graph.nodes import (
    EntityLookup,
    NodeConstructionError,
    fit_entity_vocabulary,
    index_transactions,
    validate_feature_alignment,
)
from fraud_detection.splitting.pipeline import sha256


def _transactions() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "TransactionID": [10, 11, 12],
            "TransactionDT": [1, 1, 2],
            "isFraud": [0, 1, 0],
        }
    )


def test_transaction_indices_and_label_separation() -> None:
    transactions, labels = index_transactions(_transactions())
    assert transactions.to_dict(as_series=False) == {
        "node_index": [0, 1, 2],
        "TransactionID": [10, 11, 12],
        "TransactionDT": [1, 1, 2],
    }
    assert labels.columns == ["node_index", "isFraud"]
    assert labels["isFraud"].to_list() == [0, 1, 0]
    assert index_transactions(_transactions())[0].equals(transactions)


@pytest.mark.parametrize(
    "ids,times,labels",
    [
        ([11, 10, 12], [1, 1, 2], [0, 1, 0]),
        ([10, 10, 12], [1, 2, 3], [0, 1, 0]),
        ([10, 11, 12], [1, 2, 1], [0, 1, 0]),
        ([10, 11, 12], [1, 2, 3], [0, 2, 0]),
    ],
)
def test_invalid_transaction_order_or_labels(
    ids: list[int], times: list[int], labels: list[int]
) -> None:
    with pytest.raises(NodeConstructionError):
        index_transactions(
            pl.DataFrame(
                {"TransactionID": ids, "TransactionDT": times, "isFraud": labels}
            )
        )


def test_typed_vocabularies_and_frozen_lookup() -> None:
    card = EntitySource("card1", "card1", "integer")
    address = EntitySource("addr1", "addr1", "integer")
    first, missing = fit_entity_vocabulary(
        pl.Series([2.0, None, 1.0, 2.0, float("nan")]), card
    )
    second, _ = fit_entity_vocabulary(pl.Series([2.0, 1.0]), address)
    assert first.indices == {"i:1": 0, "i:2": 1}
    assert missing == 2
    assert first.to_frame()["node_index"].to_list() == [0, 1]
    assert first.lookup(1.0) == EntityLookup("known", 0, "i:1")
    assert first.lookup(None) == EntityLookup("missing", None, None)
    assert first.lookup(3.0) == EntityLookup("unseen", None, "i:3")
    with pytest.raises(TypeError):
        first.indices["i:3"] = 2  # type: ignore[index]
    assert second.lookup(1.0) == EntityLookup("known", 0, "i:1")
    assert (first.entity.node_type, "i:1") != (second.entity.node_type, "i:1")


def test_feature_alignment_rejects_shuffle_or_changed_order() -> None:
    transactions, _ = index_transactions(_transactions())
    names = ("first", "second")
    matrix = pl.DataFrame({"first": [1.0, 2.0, 3.0], "second": [0.0, 0.0, 1.0]})
    ids = transactions["TransactionID"]
    validate_feature_alignment(transactions, ids, matrix, names)
    with pytest.raises(NodeConstructionError):
        validate_feature_alignment(transactions, ids.reverse(), matrix, names)
    with pytest.raises(NodeConstructionError):
        validate_feature_alignment(
            transactions, ids, matrix.select("second", "first"), names
        )
    with pytest.raises(NodeConstructionError):
        validate_feature_alignment(
            transactions, ids, matrix.with_columns(isFraud=pl.lit(0)), names
        )


def test_serialized_indices_reproduce(tmp_path: Path) -> None:
    entity = EntitySource("device", "DeviceInfo", "string")
    first, _ = fit_entity_vocabulary(pl.Series(["B", "A", "B", None]), entity)
    second, _ = fit_entity_vocabulary(pl.Series(["B", "A", "B", None]), entity)
    first.to_frame().write_parquet(tmp_path / "first.parquet")
    second.to_frame().write_parquet(tmp_path / "second.parquet")
    assert sha256(tmp_path / "first.parquet") == sha256(tmp_path / "second.parquet")


def test_artifact_checksum_detects_mutation(tmp_path: Path) -> None:
    train_path = tmp_path / "data/splits/train.parquet"
    train_path.parent.mkdir(parents=True)
    _transactions().write_parquet(train_path)
    architecture_path = tmp_path / "configs/graph/architecture.yaml"
    architecture_path.parent.mkdir(parents=True)
    architecture_path.write_text("version: 1\n", encoding="utf-8")
    output = tmp_path / "artifacts/graph/nodes"
    output.mkdir(parents=True)
    transactions, labels = index_transactions(_transactions())
    transactions.write_parquet(output / "transactions.parquet")
    labels.write_parquet(output / "labels.parquet")
    vocabulary = output / "vocabularies"
    vocabulary.mkdir()
    files = {}
    for name in ("transactions", "labels"):
        path = output / f"{name}.parquet"
        files[name] = {
            "path": str(path.relative_to(tmp_path)),
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
        }
    entity_counts = {}
    for index in range(14):
        name = f"entity_{index}"
        path = vocabulary / f"{name}.parquet"
        pl.DataFrame(
            {"node_index": pl.Series([0], dtype=pl.UInt32), "normalized_token": ["s:a"]}
        ).write_parquet(path)
        files[name] = {
            "path": str(path.relative_to(tmp_path)),
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
        }
        entity_counts[name] = {
            "source_column": "col",
            "nodes": 1,
            "observed_rows": 3,
            "missing_rows": 0,
        }
    manifest = {
        "schema_version": 1,
        "training_sha256": sha256(train_path),
        "architecture_sha256": sha256(architecture_path),
        "entity_counts": entity_counts,
        "files": files,
        "transaction_nodes": 3,
        "features": {},
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    verify_node_artifacts(tmp_path, manifest_path)
    loaded = load_entity_vocabulary(
        tmp_path, manifest_path, EntitySource("entity_0", "col", "string")
    )
    assert loaded.lookup("a") == EntityLookup("known", 0, "s:a")
    labels.write_parquet(output / "transactions.parquet")
    with pytest.raises(NodeConstructionError, match="checksum"):
        verify_node_artifacts(tmp_path, manifest_path)
