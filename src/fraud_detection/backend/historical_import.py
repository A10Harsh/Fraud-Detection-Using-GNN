"""Explicit training-graph initialization, isolated from online inference state."""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl
from neo4j import ManagedTransaction, Query, unit_of_work

from fraud_detection.backend.graph import Neo4jGraph
from fraud_detection.models.phase9a_standalone import ENTITIES
from fraud_detection.splitting.pipeline import sha256


def entity_key(kind: str, token: str) -> str:
    """Decode Phase 6 exact typed tokens into the existing Phase 15 graph namespace."""
    if kind not in ENTITIES or not token.startswith(("i:", "s:")):
        raise ValueError("Invalid typed entity token")
    value = int(token[2:]) if token.startswith("i:") else token[2:]
    raw = json.dumps([kind, value], separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode()).hexdigest()


class TrainingGraphSource:
    """Verify only label-free graph inputs and memory-map forward edge arrays."""

    def __init__(self, root: Path, limit: int | None = None) -> None:
        node_path = root / "artifacts/graph/nodes/manifest.json"
        edge_path = root / "artifacts/graph/edges/manifest.json"
        self.nodes = json.loads(node_path.read_text())
        self.edges = json.loads(edge_path.read_text())
        if (
            self.nodes["schema_version"] != 1
            or self.edges["schema_version"] != 1
            or self.edges["node_manifest_sha256"] != sha256(node_path)
            or self.nodes["training_sha256"] != self.edges["training_sha256"]
            or self.edges["transaction_nodes"] != self.nodes["transaction_nodes"]
            or self.edges["entity_nodes"] != self.nodes["total_entity_nodes"]
            or self.edges["forward_relations"] != 14
            or self.edges["reverse_relations"] != 14
            or set(self.nodes["entity_counts"]) != set(ENTITIES)
        ):
            raise ValueError("Training graph manifest provenance changed")
        self.limit = self.nodes["transaction_nodes"] if limit is None else limit
        if not 1 <= self.limit <= self.nodes["transaction_nodes"]:
            raise ValueError("Training import limit out of bounds")
        self.data_fingerprint = hashlib.sha256(
            (sha256(node_path) + sha256(edge_path)).encode()
        ).hexdigest()
        self.full_population = self.limit == self.nodes["transaction_nodes"]
        self.fingerprint = hashlib.sha256(
            (self.data_fingerprint + str(self.limit)).encode()
        ).hexdigest()

        def checked(record: dict) -> Path:
            path = (root / record["path"]).resolve()
            if (
                not path.is_relative_to(root.resolve())
                or sha256(path) != record["sha256"]
            ):
                raise ValueError("Training graph artifact checksum/path invalid")
            return path

        transactions = pl.read_parquet(checked(self.nodes["files"]["transactions"]))
        if (
            transactions.height != self.nodes["transaction_nodes"]
            or transactions.columns != ["node_index", "TransactionID", "TransactionDT"]
            or transactions["TransactionID"].n_unique() != transactions.height
            or not np.array_equal(
                transactions["node_index"].to_numpy(), np.arange(transactions.height)
            )
        ):
            raise ValueError("Training transaction mapping changed")
        self.transactions = transactions.head(self.limit)
        self.arrays, self.entities = {}, {}
        total = 0
        for kind in ENTITIES:
            vocabulary = pl.read_parquet(checked(self.nodes["files"][kind]))
            if (
                vocabulary.columns != ["node_index", "normalized_token"]
                or vocabulary["normalized_token"].null_count() != 0
                or vocabulary.height != self.nodes["entity_counts"][kind]["nodes"]
                or vocabulary["normalized_token"].n_unique() != vocabulary.height
                or not np.array_equal(
                    vocabulary["node_index"].to_numpy(), np.arange(vocabulary.height)
                )
            ):
                raise ValueError("Typed vocabulary mapping changed")
            array = np.load(
                checked(self.edges["files"][kind]), mmap_mode="r", allow_pickle=False
            )
            if (
                array.dtype != np.int64
                or array.ndim != 2
                or array.shape[0] != 2
                or np.any(array[0, 1:] <= array[0, :-1])
                or np.any(array < 0)
                or np.any(array[0] >= transactions.height)
                or np.any(array[1] >= vocabulary.height)
                or array.shape[1]
                != self.edges["relations"][kind]["edges_each_direction"]
            ):
                raise ValueError(f"Invalid or duplicate training edges: {kind}")
            stop = int(np.searchsorted(array[0], self.limit))
            self.arrays[kind] = array[:, :stop]
            selected = (
                np.arange(vocabulary.height)
                if limit is None
                else np.unique(array[1, :stop])
            )
            tokens = vocabulary["normalized_token"].to_list()
            self.entities[kind] = [
                {"index": int(index), "key": entity_key(kind, tokens[index])}
                for index in selected
            ]
            total += array.shape[1]
        if total != self.edges["forward_edges"]:
            raise ValueError("Training relationship total changed")
        self.expected = {
            "transactions": self.limit,
            "entities": sum(map(len, self.entities.values())),
            "relationships": sum(array.shape[1] for array in self.arrays.values()),
        }


def _save(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def import_training_graph(
    graph: Neo4jGraph,
    source: TrainingGraphSource,
    checkpoint: Path,
    batch_size: int = 1000,
    restart: bool = False,
) -> dict:
    """Resume committed batches; replay uses MERGE to prevent duplicates."""
    if not 1 <= batch_size <= 5000:
        raise ValueError("Import batch size must be 1–5000")
    target = hashlib.sha256((graph.uri + graph.database).encode()).hexdigest()
    state = {
        "version": 1,
        "source": source.fingerprint,
        "target": target,
        "completed": {},
    }
    if checkpoint.exists() and not restart:
        state = json.loads(checkpoint.read_text())
        if (
            state.get("version") != 1
            or state["source"] != source.fingerprint
            or state["target"] != target
        ):
            raise ValueError("Import checkpoint belongs to another source or graph")
    graph.initialize()
    started = time.perf_counter()
    ids = source.transactions["TransactionID"].to_numpy()
    offsets = source.transactions["TransactionDT"].to_numpy()

    def write_batches(
        name: str, length: int, payload: Callable[[int, int], list[dict]], query: str
    ) -> None:
        begin = state["completed"].get(name, 0)
        with graph.driver.session(database=graph.database) as session:
            for first in range(begin, length, batch_size):
                end = min(length, first + batch_size)

                @unit_of_work(timeout=30)
                def write(tx: ManagedTransaction, rows: list[dict]) -> None:
                    result = tx.run(query, rows=rows, source=source.data_fingerprint)
                    record = result.single()
                    if record and record.get("conflicts", 0):
                        raise ValueError(
                            "Historical mapping conflicts with persisted graph"
                        )

                session.execute_write(write, payload(first, end))
                state["completed"][name] = end
                _save(checkpoint, state)

    write_batches(
        "transactions",
        len(ids),
        lambda first, end: [
            {"id": int(ids[index]), "offset": int(offsets[index]), "index": index}
            for index in range(first, end)
        ],
        "UNWIND $rows AS row MERGE (t:txn {transaction_id: row.id}) "
        "ON CREATE SET t.offset = row.offset "
        "WITH t,row, CASE WHEN t.offset <> row.offset OR t.probability IS NOT NULL "
        "OR (t.training_node_index IS NOT NULL AND t.training_node_index <> row.index) "
        "THEN 1 ELSE 0 END AS conflict "
        "SET t.training_import = $source, t.training_node_index = row.index "
        "RETURN sum(conflict) AS conflicts",
    )
    for kind in ENTITIES:
        values = source.entities[kind]
        write_batches(
            "entities_" + kind,
            len(values),
            lambda first, end, values=values: values[first:end],
            f"UNWIND $rows AS row MERGE (e:{kind} {{entity_key: row.key}}) "
            "WITH e,row,CASE WHEN e.training_node_index IS NOT NULL AND "
            "e.training_node_index <> row.index THEN 1 ELSE 0 END AS conflict "
            "SET e.training_node_index = row.index, e.training_import = $source "
            "RETURN sum(conflict) AS conflicts",
        )
        keys = {row["index"]: row["key"] for row in values}
        array = source.arrays[kind]
        write_batches(
            "edges_" + kind,
            array.shape[1],
            lambda first, end, array=array, keys=keys: [
                {"id": int(ids[array[0, index]]), "key": keys[int(array[1, index])]}
                for index in range(first, end)
            ],
            f"UNWIND $rows AS row MATCH (t:txn {{transaction_id: row.id}}), "
            f"(e:{kind} {{entity_key: row.key}}) MERGE (t)-[r:has_{kind}]->(e) "
            "SET r.training_import = $source "
            "RETURN count(r) AS written, 0 AS conflicts",
        )
    counts = verify_import(graph, source)
    if counts != source.expected:
        raise ValueError(
            f"Imported counts differ: {counts} versus {source.expected}; "
            "use --restart after graph loss"
        )
    state.update({"verified": counts, "complete": True})
    _save(checkpoint, state)
    return {
        "source_sha256": source.fingerprint,
        "expected": source.expected,
        "verified": counts,
        "runtime_seconds": time.perf_counter() - started,
        "labels_imported": False,
        "predictions_fabricated": False,
    }


def verify_import(graph: Neo4jGraph, source: TrainingGraphSource) -> dict:
    with graph.driver.session(database=graph.database) as session:
        transactions = session.run(
            Query(
                "MATCH (t:txn) WHERE t.training_import=$source "
                "AND t.training_node_index < $limit RETURN count(t) AS n",
                timeout=30,
            ),
            source=source.data_fingerprint,
            limit=source.limit,
        ).single()["n"]
        entities = relationships = 0
        for kind in ENTITIES:
            counts = session.run(
                Query(
                    f"MATCH (t:txn)-[r:has_{kind}]->(e:{kind}) "
                    "WHERE r.training_import=$source "
                    "AND t.training_node_index < $limit "
                    "RETURN count(r) AS edges, count(DISTINCT e) AS entities",
                    timeout=30,
                ),
                source=source.data_fingerprint,
                limit=source.limit,
            ).single()
            relationships += counts["edges"]
            if source.full_population:
                entities += session.run(
                    Query(
                        f"MATCH (e:{kind}) WHERE e.training_import=$source "
                        "RETURN count(e) AS n",
                        timeout=30,
                    ),
                    source=source.data_fingerprint,
                ).single()["n"]
            else:
                entities += counts["entities"]
    return {
        "transactions": transactions,
        "entities": entities,
        "relationships": relationships,
    }


def synthetic_source() -> TrainingGraphSource:
    """Six invented transactions and 14 typed namespaces for public demos."""
    source = TrainingGraphSource.__new__(TrainingGraphSource)
    source.limit = 6
    source.fingerprint = hashlib.sha256(b"phase16_synthetic_graph_v1").hexdigest()
    source.data_fingerprint = source.fingerprint
    source.full_population = True
    source.transactions = pl.DataFrame(
        {
            "node_index": range(6),
            "TransactionID": range(8_800_000_000, 8_800_000_006),
            "TransactionDT": [1, 2, 3, 4, 5, 6],
        }
    )
    numeric = {"card1", "card2", "card3", "card5", "addr1", "addr2"}
    source.entities = {
        kind: [
            {
                "index": 0,
                "key": entity_key(
                    kind, "i:9000000000" if kind in numeric else "s:synthetic-demo"
                ),
            }
        ]
        for kind in ENTITIES
    }
    source.arrays = {
        kind: np.array([range(6), [0] * 6], dtype=np.int64) for kind in ENTITIES
    }
    source.expected = {"transactions": 6, "entities": 14, "relationships": 84}
    return source


def _neo4j_password(parser: argparse.ArgumentParser) -> str:
    """Use the configured secret or securely prompt in an interactive terminal."""
    password = os.getenv("FRAUD_NEO4J_PASSWORD")
    if not password and sys.stdin.isatty():
        try:
            password = getpass.getpass("Existing Neo4j database password: ")
        except (EOFError, KeyboardInterrupt):
            parser.exit(130, "Import cancelled before connecting to Neo4j.\n")
    if not password:
        parser.error(
            "FRAUD_NEO4J_PASSWORD is not set. Export the existing database password "
            "in this terminal, or run interactively to enter it securely."
        )
    return password


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Label-free historical training graph import"
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--limit", type=int)
    parser.add_argument("--execute-full-import", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts/phase16/import_progress.json"),
    )
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--restart", action="store_true")
    args = parser.parse_args()
    if args.limit is None and not args.execute_full_import and not args.synthetic:
        parser.error(
            "Use --limit for a bounded import or --execute-full-import explicitly"
        )
    password = _neo4j_password(parser)
    source = (
        synthetic_source()
        if args.synthetic
        else TrainingGraphSource(args.root, args.limit)
    )
    graph = Neo4jGraph(
        os.getenv("FRAUD_NEO4J_URI", "bolt://127.0.0.1:7687"),
        os.getenv("FRAUD_NEO4J_USER", "neo4j"),
        password,
        os.getenv("FRAUD_NEO4J_DATABASE", "neo4j"),
    )
    try:
        print(
            json.dumps(
                import_training_graph(
                    graph, source, args.checkpoint, args.batch_size, args.restart
                ),
                indent=2,
            )
        )
    finally:
        graph.close()


if __name__ == "__main__":
    main()
