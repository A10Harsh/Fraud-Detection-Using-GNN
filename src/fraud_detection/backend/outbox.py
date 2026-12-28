"""Bounded at-least-once SQL-to-Neo4j delivery, separate from model history."""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from fraud_detection.backend.database import Database
from fraud_detection.backend.graph import GraphStore
from fraud_detection.backend.tables import GraphOutbox, ScoringBatch
from fraud_detection.models.phase9a_standalone import ENTITIES

LOGGER = logging.getLogger(__name__)
MAX_PROJECTION_TRANSACTIONS = 1024
MAX_PROJECTION_ASSOCIATIONS = 4096


def _payload(session: Session, row: GraphOutbox) -> dict:
    """Upgrade legacy projections from recorded scores, never rerun inference."""
    payload = row.payload
    if all("probability" in item for item in payload["transactions"]):
        return payload
    batch = session.get(ScoringBatch, row.batch_id)
    scores = {item["TransactionID"]: item for item in batch.response["predictions"]}
    return {
        **payload,
        "transactions": [
            {
                **item,
                "probability": scores[item["transaction_id"]]["fraud_probability"],
                "review": scores[item["transaction_id"]]["review_recommended"],
                "model_version": scores[item["transaction_id"]]["model_version"],
            }
            for item in payload["transactions"]
        ],
    }


def _groups(rows: list[GraphOutbox]) -> list[list[GraphOutbox]]:
    """Cap each graph transaction by rows as well as the SQL claim's batch limit."""
    result: list[list[GraphOutbox]] = []
    group: list[GraphOutbox] = []
    size, associations = 0, 0
    for row in rows:
        count = len(row.payload["transactions"])
        edges = sum(len(items) for items in row.payload["associations"].values())
        if group and (
            size + count > MAX_PROJECTION_TRANSACTIONS
            or associations + edges > MAX_PROJECTION_ASSOCIATIONS
        ):
            result.append(group)
            group, size, associations = [], 0, 0
        group.append(row)
        size += count
        associations += edges
    if group:
        result.append(group)
    return result


def synchronize_pending(
    database: Database,
    graph: GraphStore,
    limit: int = 10,
    *,
    raise_on_failure: bool = False,
) -> int:
    """Deliver bounded groups; acknowledge SQL only after the Neo4j commit.

    Rows remain locked through graph delivery. A lost SQL acknowledgment causes
    MERGE replay of the same immutable payload. Successful earlier groups can be
    acknowledged even if a later group fails. No model state is read or mutated.
    """
    completed = 0
    failed = False
    with database.read_session() as session, session.begin():
        rows = list(
            session.scalars(
                select(GraphOutbox)
                .where(GraphOutbox.synchronized_at.is_(None))
                .order_by(GraphOutbox.batch_id)
                .with_for_update(skip_locked=True)
                .limit(limit)
            )
        )
        for group in _groups(rows):
            for row in group:
                row.attempts += 1
            try:
                payloads = [_payload(session, row) for row in group]
                graph.synchronize(
                    {
                        "transactions": [
                            item for p in payloads for item in p["transactions"]
                        ],
                        "associations": {
                            kind: [
                                item
                                for p in payloads
                                for item in p["associations"][kind]
                            ]
                            for kind in ENTITIES
                        },
                    }
                )
            except Exception:
                LOGGER.warning("graph_projection_deferred")
                failed = True
                break
            synchronized = datetime.now(UTC)
            for row in group:
                row.synchronized_at = synchronized
            completed += len(group)
    if failed and raise_on_failure:
        # The worker backs off even when new scoring commits keep signaling it.
        raise RuntimeError("Graph projection deferred")
    return completed
