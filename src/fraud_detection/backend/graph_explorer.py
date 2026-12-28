"""Bounded structural investigation queries; these never feed the discriminator."""

from __future__ import annotations

from typing import Literal

from neo4j import Query
from pydantic import BaseModel, ConfigDict, Field, model_validator

from fraud_detection.backend.graph import Neo4jGraph
from fraud_detection.models.phase9a_standalone import ENTITIES


class GraphFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal[
        "global", "transaction", "fraud", "entity", "community", "temporal"
    ] = "global"
    transaction_id: int | None = Field(default=None, ge=0)
    entity_type: str = "card1"
    entity_key: str | None = Field(default=None, min_length=1, max_length=128)
    entity_index: int | None = Field(default=None, ge=0)
    entity_types: list[str] = Field(
        default_factory=lambda: list(ENTITIES), max_length=14
    )
    hops: int = Field(default=2, ge=1, le=2)
    min_probability: float = Field(default=0, ge=0, le=1)
    max_probability: float = Field(default=1, ge=0, le=1)
    include_unscored: bool = True
    min_offset: int | None = Field(default=None, ge=0)
    max_offset: int | None = Field(default=None, ge=0)
    node_limit: int = Field(default=150, ge=5, le=500)
    edge_limit: int = Field(default=300, ge=1, le=1500)
    neighbors_per_entity: int = Field(default=10, ge=1, le=50)

    @model_validator(mode="after")
    def valid_modes(self) -> GraphFilter:
        if self.entity_type not in ENTITIES or set(self.entity_types) - set(ENTITIES):
            raise ValueError("Unknown entity type")
        if self.mode in {"transaction", "community"} and self.transaction_id is None:
            raise ValueError("This mode requires a transaction ID")
        if self.mode == "entity" and (self.entity_key is None) == (
            self.entity_index is None
        ):
            raise ValueError(
                "Entity mode requires exactly one typed key or training index"
            )
        if self.mode == "entity" and self.entity_type not in self.entity_types:
            raise ValueError("Include the selected entity type in the type filter")
        if self.min_probability > self.max_probability or (
            self.min_offset is not None
            and self.max_offset is not None
            and self.min_offset > self.max_offset
        ):
            raise ValueError("Filter minimum exceeds maximum")
        return self


def _predicate(variable: str = "t") -> str:
    return (
        f"($low IS NULL OR {variable}.offset >= $low) "
        f"AND ($high IS NULL OR {variable}.offset <= $high) "
        f"AND (({variable}.probability IS NULL AND $unscored) OR "
        f"({variable}.probability >= $pmin AND {variable}.probability <= $pmax))"
    )


def _parameters(filters: GraphFilter) -> dict:
    return {
        "low": filters.min_offset,
        "high": filters.max_offset,
        "unscored": filters.include_unscored,
        "pmin": filters.min_probability,
        "pmax": filters.max_probability,
        "types": filters.entity_types,
        "cap": filters.edge_limit,
        "neighbors": filters.neighbors_per_entity,
    }


def graph_statistics(graph: Neo4jGraph) -> dict:
    """Use Neo4j's typed count store rather than rendering or enumerating the graph."""
    nodes, relationships = {}, {}
    with graph.driver.session(database=graph.database) as session:
        for kind in ("txn", *ENTITIES):
            nodes[kind] = session.run(
                Query(f"MATCH (n:{kind}) RETURN count(n) AS n", timeout=5)
            ).single()["n"]
        for kind in ENTITIES:
            relationships[f"has_{kind}"] = session.run(
                Query(f"MATCH ()-[r:has_{kind}]->() RETURN count(r) AS n", timeout=5)
            ).single()["n"]
        offsets = session.run(
            Query(
                "MATCH (t:txn) RETURN min(t.offset) AS low, max(t.offset) AS high",
                timeout=5,
            )
        ).single()
    return {
        "node_counts": nodes,
        "relationship_counts": relationships,
        "nodes": sum(nodes.values()),
        "relationships": sum(relationships.values()),
        "node_types": 15,
        "logical_relationship_types": 14,
        "model_directed_relation_types": 28,
        "offset_range": [offsets["low"], offsets["high"]],
    }


def explore(graph: Neo4jGraph, filters: GraphFilter) -> dict:
    """Retrieve at most two hops with per-hub caps before constructing a response."""
    parameters = _parameters(filters)
    seed_cap = min(30, max(1, filters.node_limit // 4))
    with graph.driver.session(database=graph.database) as session:
        selected_key = filters.entity_key
        if filters.mode == "entity" and selected_key is None:
            match = session.run(
                Query(
                    f"MATCH (e:{filters.entity_type} {{training_node_index: $index}}) "
                    "RETURN e.entity_key AS key",
                    timeout=5,
                ),
                index=filters.entity_index,
            ).single()
            selected_key = match["key"] if match else None
        if filters.mode == "entity":
            query = (
                f"MATCH (e:{filters.entity_type} {{entity_key: $key}}) "
                f"MATCH (t:txn)-[:has_{filters.entity_type}]->(e) WHERE {_predicate()} "
                "RETURN t LIMIT $seeds"
            )
        else:
            condition = ""
            if filters.mode in {"transaction", "community"}:
                condition = "t.transaction_id = $id AND "
            elif filters.mode == "fraud":
                condition = "t.review = true AND "
            query = (
                f"MATCH (t:txn) WHERE {condition}{_predicate()} RETURN t LIMIT $seeds"
            )
        seeds = [
            dict(row["t"])
            for row in session.run(
                Query(query, timeout=5),
                **parameters,
                id=filters.transaction_id,
                key=selected_key,
                seeds=min(seed_cap, filters.neighbors_per_entity)
                if filters.mode == "entity"
                else seed_cap,
            )
        ]
        nodes: dict[str, dict] = {}
        edges: dict[tuple[str, str], dict] = {}

        def add_transaction(value: dict) -> str:
            identifier = "txn:" + str(value["transaction_id"])
            if identifier not in nodes and len(nodes) < filters.node_limit:
                allowed = {
                    key: value[key]
                    for key in (
                        "transaction_id",
                        "offset",
                        "probability",
                        "review",
                        "model_version",
                        "training_import",
                        "training_node_index",
                    )
                    if key in value
                }
                nodes[identifier] = {**allowed, "id": identifier, "type": "txn"}
            return identifier

        def add_rows(rows: object, kind: str | None = None) -> None:
            for row in rows:
                if len(edges) >= filters.edge_limit:
                    break
                transaction, entity = dict(row["t"]), dict(row["e"])
                entity_kind = kind or row["kind"]
                tx_id = "txn:" + str(transaction["transaction_id"])
                entity_id = entity_kind + ":" + entity["entity_key"]
                needed = int(tx_id not in nodes) + int(entity_id not in nodes)
                if len(nodes) + needed > filters.node_limit:
                    continue
                add_transaction(transaction)
                allowed = {
                    key: entity[key]
                    for key in ("entity_key", "training_import", "training_node_index")
                    if key in entity
                }
                nodes[entity_id] = {**allowed, "id": entity_id, "type": entity_kind}
                edges[tx_id, entity_id] = {
                    "source": tx_id,
                    "target": entity_id,
                    "relation": "has_" + entity_kind,
                }

        for seed in seeds:
            add_transaction(seed)
        if filters.mode == "entity":
            root = session.run(
                Query(
                    f"MATCH (e:{filters.entity_type} {{entity_key: $key}}) RETURN e",
                    timeout=5,
                ),
                key=selected_key,
            ).single()
            if root:
                value = dict(root["e"])
                identifier = filters.entity_type + ":" + value["entity_key"]
                nodes[identifier] = {
                    **{
                        key: value[key]
                        for key in (
                            "entity_key",
                            "training_import",
                            "training_node_index",
                        )
                        if key in value
                    },
                    "id": identifier,
                    "type": filters.entity_type,
                }
                add_rows(
                    ({"t": seed, "e": value} for seed in seeds), filters.entity_type
                )
        ids = [row["transaction_id"] for row in seeds]
        first = session.run(
            Query(
                "UNWIND $ids AS id MATCH (t:txn {transaction_id: id})-[r]->(e) "
                "WHERE labels(e)[0] IN $types AND type(r) IN $relations "
                "RETURN t,e,labels(e)[0] AS kind LIMIT $cap",
                timeout=5,
            ),
            **parameters,
            ids=[] if filters.mode == "entity" and filters.hops == 1 else ids,
            relations=["has_" + kind for kind in ENTITIES],
        )
        add_rows(first)
        if filters.hops == 2 and filters.mode != "entity":
            for kind in filters.entity_types:
                keys = [
                    node["entity_key"]
                    for node in list(nodes.values())
                    if node["type"] == kind
                ]
                if not keys or len(edges) >= filters.edge_limit:
                    continue
                query = (
                    f"UNWIND $keys AS key MATCH (e:{kind} {{entity_key: key}}) "
                    "CALL (e) { "
                    f"MATCH (t:txn)-[:has_{kind}]->(e) WHERE "
                    + ("t.review = true AND " if filters.mode == "fraud" else "")
                    + f"{_predicate()} "
                    "RETURN t LIMIT $neighbors } RETURN t,e LIMIT $cap"
                )
                add_rows(
                    session.run(Query(query, timeout=5), **parameters, keys=keys), kind
                )
        degree = None
        if filters.mode == "entity":
            degree = session.run(
                Query(
                    f"MATCH (e:{filters.entity_type} {{entity_key: $key}}) "
                    "RETURN count { (e)<--(:txn) } AS degree",
                    timeout=5,
                ),
                key=selected_key,
            ).single()
            degree = degree["degree"] if degree else None
    result = {
        "nodes": list(nodes.values()),
        "edges": list(edges.values()),
        "mode": filters.mode,
        "entity_degree": degree,
        "limits": filters.model_dump(),
        "bounded_view": True,
        "selection": "bounded_structural_sample_not_population_estimate",
        "semantics": "shared_attributes_not_verified_identities_or_fraud_rings",
    }
    if filters.mode == "community":
        result["components"] = connected_groups(result["nodes"], result["edges"])
    return result


def connected_groups(nodes: list[dict], edges: list[dict]) -> list[list[str]]:
    """Connected groups of this bounded view, not a full-network community partition."""
    adjacency = {node["id"]: set() for node in nodes}
    for edge in edges:
        adjacency[edge["source"]].add(edge["target"])
        adjacency[edge["target"]].add(edge["source"])
    groups = []
    while adjacency:
        pending = [next(iter(adjacency))]
        group = []
        while pending:
            node = pending.pop()
            if node in adjacency:
                pending.extend(adjacency.pop(node))
                group.append(node)
        groups.append(sorted(group))
    return groups
