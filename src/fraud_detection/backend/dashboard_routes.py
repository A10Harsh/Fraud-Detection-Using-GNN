"""Authenticated dashboard endpoints; UI processes never open database/model files."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, Query

from fraud_detection.backend.exploration import (
    TransactionFilter,
    overview,
    search_transactions,
)
from fraud_detection.backend.graph_explorer import (
    GraphFilter,
    explore,
    graph_statistics,
)
from fraud_detection.backend.performance import performance_report
from fraud_detection.backend.routes import RuntimeDependency, authenticate
from fraud_detection.backend.schemas import BatchRequest, TransactionInput
from fraud_detection.backend.service import ServiceError

router = APIRouter(prefix="/dashboard", dependencies=[Depends(authenticate)])


@router.get("/contract")
def contract(context: RuntimeDependency) -> dict:
    with context.service.lock:
        offset = context.service.engine.history_times[-1] + 1
        example = {name: None for name in TransactionInput.model_fields}
        example.update(
            {
                "TransactionID": max(context.service.engine.seen_ids) + 1,
                "TransactionDT": offset,
                "TransactionAmt": 12.5,
                "identity_available": False,
                "ProductCD": "W",
                "C1": 1.0,
                "card1": 1000,
            }
        )
    return {
        "schema": TransactionInput.model_json_schema(),
        "example": example,
        "threshold": context.service.engine.config["threshold"],
        "batch_limit": context.settings.max_batch_size,
        "history_offset": offset - 1,
        "body_limit": context.settings.max_body_bytes,
        "temporal_policy": "complete_tied_groups_after_history_reject_late_rows",
    }


@router.post("/validate")
def validate_batch(body: BatchRequest) -> dict:
    """Validate without scoring, fitting preprocessing or advancing temporal history."""
    return {
        "valid": True,
        "rows": len(body.transactions),
        "transactions": [row.model_dump() for row in body.transactions],
    }


@router.get("/transactions")
def transactions(
    context: RuntimeDependency, filters: Annotated[TransactionFilter, Query()]
) -> dict:
    return search_transactions(context.service.database, filters)


@router.get("/overview")
def overview_data(context: RuntimeDependency) -> dict:
    return overview(context.service.database)


@router.post("/graph")
def graph_data(filters: GraphFilter, context: RuntimeDependency) -> dict:
    try:
        return explore(context.graph, filters)
    except Exception as exc:
        raise ServiceError(503, "graph_projection_unavailable") from exc


@router.get("/graph/statistics")
def graph_counts(context: RuntimeDependency) -> dict:
    try:
        return graph_statistics(context.graph)
    except Exception as exc:
        raise ServiceError(503, "graph_projection_unavailable") from exc


@lru_cache(maxsize=1)
def _performance(root: Path) -> dict:
    return performance_report(root)


@router.get("/performance")
def performance(context: RuntimeDependency) -> dict:
    try:
        return _performance(Path.cwd())
    except (ValueError, OSError, KeyError) as exc:
        raise ServiceError(503, "verified_evaluation_evidence_unavailable") from exc
