"""SQLAlchemy 2 operational schema; PostgreSQL is the authoritative event store."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class ModelVersion(Base):
    __tablename__ = "serving_model_versions"
    bundle_sha256: Mapped[str] = mapped_column(String(64), primary_key=True)
    version: Mapped[str] = mapped_column(String(120), unique=True)
    threshold: Mapped[float] = mapped_column(Float)
    contract: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    __table_args__ = (CheckConstraint("threshold > 0 AND threshold < 1"),)


class ScoringBatch(Base):
    __tablename__ = "scoring_batches"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    idempotency_key: Mapped[str] = mapped_column(String(128), unique=True)
    request_sha256: Mapped[str] = mapped_column(String(64))
    model_sha256: Mapped[str] = mapped_column(
        ForeignKey("serving_model_versions.bundle_sha256")
    )
    response: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class Transaction(Base):
    __tablename__ = "serving_transactions"
    transaction_id: Mapped[int] = mapped_column(
        BigInteger, primary_key=True, autoincrement=False
    )
    offset: Mapped[int] = mapped_column("transaction_dt", BigInteger)
    batch_id: Mapped[int] = mapped_column(ForeignKey("scoring_batches.id"))
    position: Mapped[int] = mapped_column(Integer)
    payload: Mapped[dict] = mapped_column(JSON)
    received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    __table_args__ = (
        UniqueConstraint("batch_id", "position"),
        CheckConstraint("transaction_dt >= 0 AND position >= 0"),
        Index("ix_transactions_offset_id", "transaction_dt", "transaction_id"),
    )


class Prediction(Base):
    __tablename__ = "serving_predictions"
    transaction_id: Mapped[int] = mapped_column(
        ForeignKey("serving_transactions.transaction_id"), primary_key=True
    )
    model_sha256: Mapped[str] = mapped_column(
        ForeignKey("serving_model_versions.bundle_sha256")
    )
    raw_score: Mapped[float] = mapped_column(Float)
    probability: Mapped[float] = mapped_column(Float)
    review_recommended: Mapped[bool] = mapped_column(Boolean)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    __table_args__ = (
        CheckConstraint("probability >= 0 AND probability <= 1"),
        Index("ix_predictions_review_id", "review_recommended", "transaction_id"),
    )


class GraphOutbox(Base):
    __tablename__ = "graph_outbox"
    batch_id: Mapped[int] = mapped_column(
        ForeignKey("scoring_batches.id"), primary_key=True
    )
    payload: Mapped[dict] = mapped_column(JSON)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    synchronized_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    __table_args__ = (Index("ix_outbox_pending", "synchronized_at", "batch_id"),)
