"""PostgreSQL lifecycle and session lease for one ordered inference writer."""

from __future__ import annotations

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.orm import Session

# Fixed application namespace; a second API worker must fail rather than fork history.
WRITER_LOCK = 150014


class Database:
    """One writer connection owns the lease and all authoritative scoring commits."""

    def __init__(self, url: str) -> None:
        self.engine: Engine = create_engine(
            url, pool_pre_ping=True, hide_parameters=True
        )
        self.writer: Connection | None = None

    def acquire_writer(self) -> None:
        """Hold the PostgreSQL advisory lease until application shutdown."""
        if self.engine.dialect.name != "postgresql":
            raise ValueError("The operational service requires PostgreSQL")
        self.writer = self.engine.connect()
        acquired = self.writer.execute(
            text("SELECT pg_try_advisory_lock(:key)"), {"key": WRITER_LOCK}
        ).scalar_one()
        self.writer.commit()
        if not acquired:
            self.writer.close()
            self.writer = None
            raise RuntimeError(
                "An inference writer already owns this database; use one worker"
            )

    def write_session(self) -> Session:
        """Use the leased connection so losing it also aborts authoritative writes."""
        if self.writer is None or self.writer.closed or self.writer.invalidated:
            raise RuntimeError("Inference writer lease lost; restart required")
        return Session(bind=self.writer, expire_on_commit=False)

    def read_session(self) -> Session:
        return Session(self.engine, expire_on_commit=False)

    def close(self) -> None:
        if self.writer is not None:
            try:
                if not self.writer.invalidated:
                    self.writer.rollback()
                    self.writer.execute(
                        text("SELECT pg_advisory_unlock(:key)"), {"key": WRITER_LOCK}
                    )
                    self.writer.commit()
            finally:
                self.writer.close()
        self.engine.dispose()
