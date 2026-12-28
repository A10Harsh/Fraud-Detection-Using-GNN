"""Application startup, model lifetime and recoverable graph projection worker."""

from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import text

from fraud_detection.backend.config import Settings, validate_availability
from fraud_detection.backend.database import Database
from fraud_detection.backend.graph import GraphStore, Neo4jGraph
from fraud_detection.backend.service import InferenceService, synchronize_pending
from fraud_detection.models.phase9a_standalone import sha256
from fraud_detection.models.phase14_inference import E4InferenceEngine

LOGGER = logging.getLogger(__name__)
# Coalesce short bursts after idle wake-up without throttling an existing backlog.
PROJECTION_COALESCE_SECONDS = 0.01


@dataclass
class Runtime:
    service: InferenceService
    graph: GraphStore
    settings: Settings
    graph_initialized: bool = False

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
        if settings.inference_mode == "synthetic":
            from fraud_detection.backend.synthetic import synthetic_engine

            engine = synthetic_engine()
            bundle_hash = hashlib.sha256(
                Path(__file__).with_name("synthetic.py").read_bytes()
            ).hexdigest()
        else:
            engine = E4InferenceEngine(
                settings.bundle, model_version=settings.model_version
            )
            bundle_hash = sha256(settings.bundle.read_bytes())
        availability = validate_availability(
            settings.availability, engine.data.manifest["entities"]
        )
        service = InferenceService(engine, database, bundle_hash, availability)
        service.recover()
        initialized = False
        try:
            graph.initialize()
            initialized = True
        except Exception:
            LOGGER.warning("graph_initialization_deferred")
        return Runtime(service, graph, settings, graph_initialized=initialized)
    except Exception:
        graph.close()
        database.close()
        raise


async def projection_worker(runtime: Runtime, stop: asyncio.Event) -> None:
    """Drain while making progress; wake on commits and poll for lost notifications."""
    requested = runtime.service.projection_requested
    while not stop.is_set():
        # Clear before the scan so commits during delivery remain observable hints.
        requested.clear()
        try:
            if not runtime.graph_initialized:
                if isinstance(runtime.graph, Neo4jGraph):
                    await asyncio.to_thread(runtime.graph.initialize)
                runtime.graph_initialized = True
            completed = await asyncio.to_thread(
                synchronize_pending,
                runtime.service.database,
                runtime.graph,
                raise_on_failure=True,
            )
            if completed:
                continue
            notified = await asyncio.to_thread(
                requested.wait, runtime.settings.sync_interval_seconds
            )
            if notified and not stop.is_set():
                try:
                    await asyncio.wait_for(stop.wait(), PROJECTION_COALESCE_SECONDS)
                except TimeoutError:
                    pass
        except Exception:
            LOGGER.warning("graph_projection_worker_unavailable")
            # A failing graph must not trigger a busy loop during sustained writes.
            try:
                await asyncio.wait_for(
                    stop.wait(), runtime.settings.sync_interval_seconds
                )
            except TimeoutError:
                pass
