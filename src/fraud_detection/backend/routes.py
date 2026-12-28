"""HTTP routes with dependency-injected inference and database services."""

from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import APIRouter, Depends, Header, Query, Request
from sqlalchemy import text

from fraud_detection.backend.runtime import Runtime
from fraud_detection.backend.schemas import (
    BatchRequest,
    PredictionResponse,
    SingleRequest,
)
from fraud_detection.backend.service import ServiceError


def runtime(request: Request) -> Runtime:
    return request.app.state.runtime


def authenticate(
    request: Request, x_api_key: Annotated[str | None, Header()] = None
) -> None:
    expected = request.app.state.runtime.settings.api_key
    if x_api_key is None or not secrets.compare_digest(
        x_api_key.encode(), expected.encode()
    ):
        raise ServiceError(401, "invalid_api_key")


router = APIRouter(dependencies=[Depends(authenticate)])
RuntimeDependency = Annotated[Runtime, Depends(runtime)]
Key = Annotated[
    str,
    Header(
        alias="Idempotency-Key",
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9._:-]+$",
    ),
]


@router.get("/ready")
def ready(context: RuntimeDependency) -> dict:
    with context.service.lock:
        if not context.service.ready:
            raise ServiceError(503, "inference_unavailable")
        try:
            with context.service.database.write_session() as session, session.begin():
                session.execute(text("SELECT 1"))
        except Exception as exc:
            context.service.ready = False
            raise ServiceError(503, "inference_unavailable_restart_required") from exc
    return {
        "ready": True,
        "graph_pending_batches": context.service.pending_graph_batches(),
        "status": "experimental_portfolio_only",
    }


@router.get("/model")
def model_info(context: RuntimeDependency) -> dict:
    service = context.service
    with service.lock:
        return {
            "version": service.engine.model_version,
            "inference_mode": context.settings.inference_mode,
            "bundle_sha256": service.bundle_sha256,
            "threshold": service.engine.config["threshold"],
            "calibrator": service.engine.config["calibrator"]["method"],
            "feature_order": service.engine.data.manifest["features"],
            "history_offset": service.engine.history_times[-1],
            "serving_evidence": service.availability["evidence"],
            "status": "experimental_portfolio_only",
            "production_approved": False,
        }


@router.post("/predictions", response_model=PredictionResponse)
def predict(
    body: SingleRequest, context: RuntimeDependency, idempotency_key: Key
) -> dict:
    return context.service.predict(idempotency_key, [body.transaction.model_dump()])


@router.post("/predictions/batch", response_model=PredictionResponse)
def predict_batch(
    body: BatchRequest, context: RuntimeDependency, idempotency_key: Key
) -> dict:
    if len(body.transactions) > context.settings.max_batch_size:
        raise ServiceError(413, "batch_too_large")
    return context.service.predict(
        idempotency_key, [row.model_dump() for row in body.transactions]
    )


@router.get("/transactions")
def transactions(
    context: RuntimeDependency,
    after: Annotated[int, Query(ge=-1)] = -1,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
) -> dict:
    rows = context.service.history(after, limit)
    return {"items": rows, "next_after": rows[-1]["TransactionID"] if rows else None}


@router.get("/alerts")
def alerts(
    context: RuntimeDependency,
    after: Annotated[int, Query(ge=-1)] = -1,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
) -> dict:
    rows = context.service.history(after, limit, alerts_only=True)
    return {
        "items": rows,
        "next_after": rows[-1]["TransactionID"] if rows else None,
        "meaning": "threshold_review_recommendation_not_confirmed_fraud",
    }


@router.get("/graph/neighborhood/{transaction_id}")
def neighborhood(
    transaction_id: int,
    context: RuntimeDependency,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
) -> dict:
    if transaction_id < 0:
        raise ServiceError(422, "invalid_transaction_id")
    try:
        return context.graph.neighborhood(transaction_id, limit)
    except Exception as exc:
        raise ServiceError(503, "graph_projection_unavailable") from exc


@router.get("/analytics")
def analytics(context: RuntimeDependency) -> dict:
    return context.service.analytics()
