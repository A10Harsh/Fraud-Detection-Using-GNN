"""Serialized temporal inference with atomic authoritative persistence and recovery."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from datetime import UTC, datetime
from threading import RLock

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from fraud_detection.backend.database import Database
from fraud_detection.backend.graph import GraphStore, projection
from fraud_detection.backend.state import StateJournal
from fraud_detection.backend.tables import (
    GraphOutbox,
    ModelVersion,
    Prediction,
    ScoringBatch,
    Transaction,
)
from fraud_detection.models.phase14_inference import E4InferenceEngine

LOGGER = logging.getLogger(__name__)


class ServiceError(Exception):
    """A public, payload-free application error."""

    def __init__(self, status: int, code: str) -> None:
        self.status, self.code = status, code
        super().__init__(code)


class InferenceService:
    """One ordered writer per PostgreSQL database; restart replays committed batches."""

    def __init__(
        self,
        engine: E4InferenceEngine,
        database: Database,
        bundle_sha256: str,
        availability: dict,
    ) -> None:
        self.engine, self.database = engine, database
        self.bundle_sha256 = bundle_sha256
        self.availability = availability
        self.lock = RLock()
        self.ready = False

    def recover(self) -> None:
        """Replay original request groups and verify predictions and RNG state."""
        with self.lock, self.database.write_session() as session, session.begin():
            stored = session.get(ModelVersion, self.bundle_sha256)
            if stored is None:
                session.add(
                    ModelVersion(
                        bundle_sha256=self.bundle_sha256,
                        version=self.engine.model_version,
                        threshold=self.engine.config["threshold"],
                        contract={
                            "frozen": self.engine.config,
                            "availability": self.availability,
                        },
                    )
                )
                session.flush()
            elif (
                stored.version != self.engine.model_version
                or stored.threshold != self.engine.config["threshold"]
                or stored.contract["frozen"] != self.engine.config
                or stored.contract["availability"] != self.availability
            ):
                raise RuntimeError("Persisted model/availability contract changed")
            batches = session.scalars(
                select(ScoringBatch)
                .order_by(ScoringBatch.id)
                .execution_options(yield_per=1)
            )
            for batch in batches:
                if batch.model_sha256 != self.bundle_sha256:
                    raise RuntimeError(
                        "A different model owns persisted inference history"
                    )
                records = list(
                    session.execute(
                        select(Transaction, Prediction)
                        .outerjoin(Prediction)
                        .where(Transaction.batch_id == batch.id)
                        .order_by(Transaction.position)
                    )
                )
                payloads = [row.payload for row, _ in records]
                if _request_hash(payloads) != batch.request_sha256:
                    raise RuntimeError(
                        "Persisted request hash mismatch; serving blocked"
                    )
                actual = self.engine.score_batch(payloads)
                expected = batch.response["predictions"]
                if len(actual) != len(expected) or any(
                    not _same_prediction(left, right)
                    for left, right in zip(actual, expected, strict=True)
                ):
                    raise RuntimeError(
                        "Restart prediction parity failed; serving blocked"
                    )
                for (transaction, prediction), result in zip(
                    records, actual, strict=True
                ):
                    if (
                        prediction is None
                        or prediction.model_sha256 != self.bundle_sha256
                        or transaction.transaction_id != result["TransactionID"]
                        or transaction.offset != result["TransactionDT"]
                        or not math.isclose(
                            prediction.raw_score,
                            result["raw_score"],
                            abs_tol=1e-6,
                            rel_tol=0,
                        )
                        or not math.isclose(
                            prediction.probability,
                            result["fraud_probability"],
                            abs_tol=1e-6,
                            rel_tol=0,
                        )
                        or prediction.review_recommended != result["review_recommended"]
                    ):
                        raise RuntimeError(
                            "Persisted prediction row mismatch; serving blocked"
                        )
        self.ready = True

    def predict(self, key: str, records: list[dict]) -> dict:
        """Commit a whole request or restore its in-memory history and RNG state."""
        request_hash = _request_hash(records)
        with self.lock:
            if not self.ready:
                raise ServiceError(503, "inference_unavailable_restart_required")
            journal: StateJournal | None = None
            try:
                with self.database.write_session() as session, session.begin():
                    previous = session.scalar(
                        select(ScoringBatch).where(ScoringBatch.idempotency_key == key)
                    )
                    if previous is not None:
                        if previous.request_sha256 != request_hash:
                            raise ServiceError(409, "idempotency_key_payload_conflict")
                        return previous.response
                    if records[0]["TransactionDT"] <= self.engine.history_times[
                        -1
                    ] or any(
                        row["TransactionID"] in self.engine.seen_ids for row in records
                    ):
                        raise ServiceError(409, "late_tied_or_duplicate_transaction")
                    journal = StateJournal(self.engine, records)
                    predictions = self.engine.score_batch(records)
                    if any(not math.isfinite(row["raw_score"]) for row in predictions):
                        raise RuntimeError("Nonfinite inference output")
                    response = {
                        "predictions": predictions,
                        "status": "experimental_portfolio_only",
                    }
                    self._persist_batch(session, key, request_hash, records, response)
                return response
            except ServiceError:
                if journal is not None:
                    journal.restore()
                raise
            except ValueError as exc:
                if journal is not None:
                    journal.restore()
                raise ServiceError(422, "invalid_frozen_feature_input") from exc
            except Exception as exc:
                if journal is not None:
                    journal.restore()
                # A lost commit acknowledgment is ambiguous: restart from SQL.
                # Retrying immediately could use stale in-memory history.
                self.ready = False
                LOGGER.error("inference_commit_failed_restart_required")
                raise ServiceError(
                    503, "inference_unavailable_restart_required"
                ) from exc

    def _persist_batch(
        self,
        session: Session,
        key: str,
        request_hash: str,
        records: list[dict],
        response: dict,
    ) -> None:
        """Stage events, aligned predictions and projection in one transaction."""
        batch = ScoringBatch(
            idempotency_key=key,
            request_sha256=request_hash,
            model_sha256=self.bundle_sha256,
            response=response,
        )
        session.add(batch)
        session.flush()
        session.add_all(
            [
                Transaction(
                    transaction_id=record["TransactionID"],
                    offset=record["TransactionDT"],
                    batch_id=batch.id,
                    position=position,
                    payload=record,
                )
                for position, record in enumerate(records)
            ]
        )
        session.flush()
        session.add_all(
            [
                Prediction(
                    transaction_id=result["TransactionID"],
                    model_sha256=self.bundle_sha256,
                    raw_score=result["raw_score"],
                    probability=result["fraud_probability"],
                    review_recommended=result["review_recommended"],
                )
                for result in response["predictions"]
            ]
        )
        session.add(
            GraphOutbox(
                batch_id=batch.id,
                attempts=0,
                payload=projection(
                    records,
                    response["predictions"],
                    self.engine.data.manifest["entities"],
                ),
            )
        )

    def history(
        self, after: int, limit: int, *, alerts_only: bool = False
    ) -> list[dict]:
        """Keyset pagination exposes only this service's persisted transactions."""
        query = (
            select(Transaction, Prediction)
            .join(Prediction)
            .where(Transaction.transaction_id > after)
            .order_by(Transaction.transaction_id)
            .limit(limit)
        )
        if alerts_only:
            query = query.where(Prediction.review_recommended.is_(True))
        with self.database.read_session() as session:
            return [
                {
                    "TransactionID": transaction.transaction_id,
                    "TransactionDT": transaction.offset,
                    "raw_score": prediction.raw_score,
                    "fraud_probability": prediction.probability,
                    "review_recommended": prediction.review_recommended,
                    "received_at": transaction.received_at.isoformat(),
                }
                for transaction, prediction in session.execute(query)
            ]

    def analytics(self) -> dict:
        with self.database.read_session() as session:
            count, mean = session.execute(
                select(
                    func.count(Prediction.transaction_id),
                    func.avg(Prediction.probability),
                )
            ).one()
            reviews = session.scalar(
                select(func.count())
                .select_from(Prediction)
                .where(Prediction.review_recommended.is_(True))
            )
            pending = session.scalar(
                select(func.count())
                .select_from(GraphOutbox)
                .where(GraphOutbox.synchronized_at.is_(None))
            )
            return {
                "transactions": count,
                "review_recommendations": reviews,
                "mean_probability": mean,
                "graph_pending_batches": pending,
                "status": "experimental_portfolio_only",
            }


def _request_hash(records: list[dict]) -> str:
    return hashlib.sha256(
        json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _same_prediction(left: dict, right: dict) -> bool:
    return all(
        left[name] == right[name]
        for name in (
            "TransactionID",
            "TransactionDT",
            "model_version",
            "entity_status",
            "review_recommended",
        )
    ) and all(
        math.isclose(left[name], right[name], rel_tol=0, abs_tol=1e-6)
        for name in ("raw_score", "fraud_probability")
    )


def synchronize_pending(database: Database, graph: GraphStore, limit: int = 10) -> int:
    """At-least-once outbox delivery; MERGE tolerates crash after Neo4j commit."""
    completed = 0
    for _ in range(limit):
        with database.read_session() as session, session.begin():
            row = session.scalar(
                select(GraphOutbox)
                .where(GraphOutbox.synchronized_at.is_(None))
                .order_by(GraphOutbox.batch_id)
                .with_for_update(skip_locked=True)
                .limit(1)
            )
            if row is None:
                break
            row.attempts += 1
            try:
                payload = row.payload
                if any("probability" not in item for item in payload["transactions"]):
                    # Upgrade pre-dashboard outbox payloads using recorded scores only.
                    batch = session.get(ScoringBatch, row.batch_id)
                    scores = {
                        item["TransactionID"]: item
                        for item in batch.response["predictions"]
                    }
                    payload = {
                        **payload,
                        "transactions": [
                            {
                                **item,
                                "probability": scores[item["transaction_id"]][
                                    "fraud_probability"
                                ],
                                "review": scores[item["transaction_id"]][
                                    "review_recommended"
                                ],
                                "model_version": scores[item["transaction_id"]][
                                    "model_version"
                                ],
                            }
                            for item in payload["transactions"]
                        ],
                    }
                graph.synchronize(payload)
            except Exception:
                LOGGER.warning("graph_projection_deferred")
                break
            row.synchronized_at = datetime.now(UTC)
            completed += 1
    return completed
