"""Backend migrations use only the environment-supplied database URL."""

from __future__ import annotations

import os

from alembic import context
from sqlalchemy import create_engine

from fraud_detection.backend.tables import Base


def run() -> None:
    url = os.environ["FRAUD_DATABASE_URL"]
    if context.is_offline_mode():
        context.configure(url=url, target_metadata=Base.metadata, literal_binds=True)
        with context.begin_transaction():
            context.run_migrations()
        return
    engine = create_engine(url, hide_parameters=True)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=Base.metadata)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


run()
