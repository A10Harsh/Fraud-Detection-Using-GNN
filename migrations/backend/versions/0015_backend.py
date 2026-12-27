"""Authoritative serving events, frozen model metadata, predictions and graph outbox."""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0015_backend"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "serving_model_versions",
        sa.Column("bundle_sha256", sa.String(64), primary_key=True),
        sa.Column("version", sa.String(120), nullable=False, unique=True),
        sa.Column("threshold", sa.Float(), nullable=False),
        sa.Column("contract", sa.JSON(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint("threshold > 0 AND threshold < 1"),
    )
    op.create_table(
        "scoring_batches",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("idempotency_key", sa.String(128), nullable=False, unique=True),
        sa.Column("request_sha256", sa.String(64), nullable=False),
        sa.Column(
            "model_sha256",
            sa.String(64),
            sa.ForeignKey("serving_model_versions.bundle_sha256"),
            nullable=False,
        ),
        sa.Column("response", sa.JSON(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_table(
        "serving_transactions",
        sa.Column(
            "transaction_id", sa.BigInteger(), primary_key=True, autoincrement=False
        ),
        sa.Column("transaction_dt", sa.BigInteger(), nullable=False),
        sa.Column(
            "batch_id",
            sa.Integer(),
            sa.ForeignKey("scoring_batches.id"),
            nullable=False,
        ),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column(
            "received_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.UniqueConstraint("batch_id", "position"),
        sa.CheckConstraint("transaction_dt >= 0 AND position >= 0"),
    )
    op.create_index(
        "ix_transactions_offset_id",
        "serving_transactions",
        ["transaction_dt", "transaction_id"],
    )
    op.create_table(
        "serving_predictions",
        sa.Column(
            "transaction_id",
            sa.BigInteger(),
            sa.ForeignKey("serving_transactions.transaction_id"),
            primary_key=True,
        ),
        sa.Column(
            "model_sha256",
            sa.String(64),
            sa.ForeignKey("serving_model_versions.bundle_sha256"),
            nullable=False,
        ),
        sa.Column("raw_score", sa.Float(), nullable=False),
        sa.Column("probability", sa.Float(), nullable=False),
        sa.Column("review_recommended", sa.Boolean(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint("probability >= 0 AND probability <= 1"),
    )
    op.create_index(
        "ix_predictions_review_id",
        "serving_predictions",
        ["review_recommended", "transaction_id"],
    )
    op.create_table(
        "graph_outbox",
        sa.Column(
            "batch_id",
            sa.Integer(),
            sa.ForeignKey("scoring_batches.id"),
            primary_key=True,
        ),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("synchronized_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "ix_outbox_pending", "graph_outbox", ["synchronized_at", "batch_id"]
    )


def downgrade() -> None:
    for table in (
        "graph_outbox",
        "serving_predictions",
        "serving_transactions",
        "scoring_batches",
        "serving_model_versions",
    ):
        op.drop_table(table)
