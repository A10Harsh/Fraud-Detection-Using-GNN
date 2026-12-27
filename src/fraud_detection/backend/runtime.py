"""Application startup, model lifetime and recoverable graph projection worker."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from sqlalchemy import text

from fraud_detection.backend.config import Settings, validate_availability
from fraud_detection.backend.database import Database
from fraud_detection.backend.graph import GraphStore, Neo4jGraph
from fraud_detection.backend.service import InferenceService, synchronize_pending
from fraud_detection.models.phase9a_standalone import sha256
from fraud_detection.models.phase14_inference import E4InferenceEngine

LOGGER = logging.getLogger(__name__)


@dataclass
class Runtime:
    service: InferenceService
    graph: GraphStore
    settings: Settings

    def close(self) -> None:
        self.graph.close()
        self.service.database.close()


def build_runtime(settings: Settings) -> Runtime:
    """Verify migration, bundle and feature declaration before readiness is enabled."""
    database = Database(settings.database_url)
    graph = Neo4jGraph(
        settings.neo4j_uri,
        settings.neo4j_user,
        settings.neo4j_password,
        settings.neo4j_database,
    )
    try:
        database.acquire_writer()
        with database.read_session() as session:
            if (
                session.execute(
                    text("SELECT version_num FROM alembic_version")
                ).scalar_one()
                != "0015_backend"
            ):
                raise RuntimeError("Run the backend Alembic migration before startup")
        engine = E4InferenceEngine(
            settings.bundle, model_version=settings.model_version
        )
        availability = validate_availability(
            settings.availability, engine.data.manifest["entities"]
        )
        service = InferenceService(
            engine, database, sha256(settings.bundle.read_bytes()), availability
        )
        service.recover()
        try:
            graph.initialize()
        except Exception:
            LOGGER.warning("graph_initialization_deferred")
        return Runtime(service, graph, settings)
    except Exception:
        graph.close()
        database.close()
        raise


async def projection_worker(runtime: Runtime, stop: asyncio.Event) -> None:
    """Retry pending batches periodically; shutdown waits for in-flight delivery."""
    initialized = False
    while not stop.is_set():
        try:
            if not initialized and isinstance(runtime.graph, Neo4jGraph):
                await asyncio.to_thread(runtime.graph.initialize)
            initialized = True
            await asyncio.to_thread(
                synchronize_pending, runtime.service.database, runtime.graph
            )
        except Exception:
            LOGGER.warning("graph_projection_worker_unavailable")
        try:
            await asyncio.wait_for(stop.wait(), runtime.settings.sync_interval_seconds)
        except TimeoutError:
            pass
