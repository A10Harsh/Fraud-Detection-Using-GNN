"""Server-side operational filters and aggregate summaries for the dashboard."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import Float, Integer, case, cast, func, select
from sqlalchemy.sql.elements import ColumnElement

from fraud_detection.backend.database import Database
from fraud_detection.backend.tables import (
    GraphOutbox,
    ModelVersion,
    Prediction,
    Transaction,
)


class TransactionFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transaction_id: int | None = Field(default=None, ge=0)
    min_amount: float = Field(default=0, ge=0, allow_inf_nan=False)
    max_amount: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    min_probability: float = Field(default=0, ge=0, le=1)
    max_probability: float = Field(default=1, ge=0, le=1)
    review: bool | None = None
    min_offset: int | None = Field(default=None, ge=0)
    max_offset: int | None = Field(default=None, ge=0)
    sort: Literal["transaction_id", "offset", "amount", "probability"] = "offset"
    descending: bool = True
    page: int = Field(default=0, ge=0, le=10000)
    limit: int = Field(default=25, ge=1, le=100)

    @model_validator(mode="after")
    def ordered_bounds(self) -> TransactionFilter:
        for low, high in (
            (self.min_amount, self.max_amount),
            (self.min_probability, self.max_probability),
            (self.min_offset, self.max_offset),
        ):
            if low is not None and high is not None and low > high:
                raise ValueError("Filter minimum exceeds maximum")
        return self


def _amount() -> ColumnElement[float]:
    return cast(Transaction.payload["TransactionAmt"].as_string(), Float)


def _conditions(filters: TransactionFilter) -> list:
    clauses = [
        _amount() >= filters.min_amount,
        Prediction.probability >= filters.min_probability,
        Prediction.probability <= filters.max_probability,
    ]
    for value, expression in (
        (filters.transaction_id, Transaction.transaction_id == filters.transaction_id),
        (
            filters.max_amount,
            _amount() <= filters.max_amount if filters.max_amount is not None else True,
        ),
        (filters.review, Prediction.review_recommended == filters.review),
        (
            filters.min_offset,
            Transaction.offset >= filters.min_offset
            if filters.min_offset is not None
            else True,
        ),
        (
            filters.max_offset,
            Transaction.offset <= filters.max_offset
            if filters.max_offset is not None
            else True,
        ),
    ):
        if value is not None:
            clauses.append(expression)
    return clauses


def search_transactions(database: Database, filters: TransactionFilter) -> dict:
    """Bounded SQL pagination/sorting, with stable ID tie breaking."""
    columns = {
        "transaction_id": Transaction.transaction_id,
        "offset": Transaction.offset,
        "amount": _amount(),
        "probability": Prediction.probability,
    }
    order = columns[filters.sort]
    query = (
        select(Transaction, Prediction, ModelVersion, GraphOutbox)
        .select_from(Transaction)
        .join(Prediction, Transaction.transaction_id == Prediction.transaction_id)
        .join(ModelVersion, Prediction.model_sha256 == ModelVersion.bundle_sha256)
        .join(GraphOutbox, Transaction.batch_id == GraphOutbox.batch_id)
        .where(*_conditions(filters))
    )
    count = (
        select(func.count())
        .select_from(Transaction)
        .join(Prediction)
        .where(*_conditions(filters))
    )
    query = (
        query.order_by(
            order.desc() if filters.descending else order.asc(),
            Transaction.transaction_id,
        )
        .offset(filters.page * filters.limit)
        .limit(filters.limit)
    )
    with database.read_session() as session:
        total = session.scalar(count)
        items = []
        for transaction, prediction, model, outbox in session.execute(query):
            items.append(
                {
                    "TransactionID": transaction.transaction_id,
                    "TransactionDT": transaction.offset,
                    "TransactionAmt": transaction.payload["TransactionAmt"],
                    "raw_score": prediction.raw_score,
                    "fraud_probability": prediction.probability,
                    "review_recommended": prediction.review_recommended,
                    "model_version": model.version,
                    "payload": transaction.payload,
                    "graph_synchronized": outbox.synchronized_at is not None,
                    "received_at": transaction.received_at.isoformat(),
                }
            )
    return {
        "items": items,
        "total": total,
        "page": filters.page,
        "limit": filters.limit,
        "has_next": (filters.page + 1) * filters.limit < total,
    }


def overview(database: Database) -> dict:
    """Aggregate only live application predictions; never infer confirmed fraud."""
    with database.read_session() as session:
        aggregate = session.execute(
            select(
                func.count(Prediction.transaction_id),
                func.sum(_amount()),
                func.avg(Prediction.probability),
                func.min(Transaction.offset),
                func.max(Transaction.offset),
            )
            .select_from(Transaction)
            .join(Prediction)
        ).one()
        flagged = session.execute(
            select(func.count(), func.sum(_amount()))
            .select_from(Transaction)
            .join(Prediction)
            .where(Prediction.review_recommended.is_(True))
        ).one()
        total, amount, average, minimum, maximum = aggregate
        # Raw offsets have no verified calendar origin. Use at most 30 equal-width bins.
        width = max(1, ((maximum or 0) - (minimum or 0)) // 30 + 1)
        time_bin = cast(
            func.floor((Transaction.offset - (minimum or 0)) / width),
            Integer,
        )
        probability_bin = case(
            (Prediction.probability >= 1, 19),
            else_=cast(func.floor(Prediction.probability * 20), Integer),
        )
        trend = session.execute(
            select(
                time_bin.label("bucket"),
                func.count(),
                func.sum(cast(Prediction.review_recommended, Integer)),
            )
            .select_from(Transaction)
            .join(Prediction)
            .group_by(time_bin)
            .order_by(time_bin)
        ).all()
        histogram = session.execute(
            select(probability_bin.label("bucket"), func.count())
            .group_by(probability_bin)
            .order_by(probability_bin)
        ).all()
    return {
        "transactions": total,
        "total_amount": float(amount or 0),
        "flagged_transactions": flagged[0],
        "flagged_amount": float(flagged[1] or 0),
        "review_rate": flagged[0] / total if total else 0,
        "average_probability": average,
        "offset_range": [minimum, maximum],
        "trends": [
            {
                "offset": (minimum or 0) + bucket * width,
                "transactions": count,
                "review_recommendations": reviews,
            }
            for bucket, count, reviews in trend
        ],
        "distribution": [
            {"probability": bucket / 20, "transactions": count}
            for bucket, count in histogram
        ],
        "population": "scored_operational_transactions_only",
    }
