"""FastAPI factory with one loaded model, bounded bodies and safe error handling."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from fraud_detection.backend.config import Settings
from fraud_detection.backend.dashboard_routes import router as dashboard_router
from fraud_detection.backend.routes import router
from fraud_detection.backend.runtime import Runtime, build_runtime, projection_worker
from fraud_detection.backend.service import ServiceError
from fraud_detection.logging import configure_logging

LOGGER = logging.getLogger(__name__)


class BoundedRequestMiddleware:
    """Bound streamed/chunked bodies too; log metadata without request contents."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()
        request_id = uuid.uuid4().hex
        maximum = scope["app"].state.runtime.settings.max_body_bytes
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > maximum:
                await JSONResponse({"error": "request_too_large"}, status_code=413)(
                    scope, receive, send
                )
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break
        consumed = False

        async def buffered_receive() -> Message:
            nonlocal consumed
            if not consumed:
                consumed = True
                return {
                    "type": "http.request",
                    "body": bytes(body),
                    "more_body": False,
                }
            return await receive()

        async def safe_send(message: Message) -> None:
            if message["type"] == "http.response.start":
                message.setdefault("headers", []).append(
                    (b"x-request-id", request_id.encode())
                )
                LOGGER.info(
                    "http_request id=%s method=%s status=%s duration_ms=%.3f",
                    request_id,
                    scope["method"],
                    message["status"],
                    (time.perf_counter() - started) * 1000,
                )
            await send(message)

        await self.app(scope, buffered_receive, safe_send)


def create_app(
    settings: Settings | None = None,
    runtime_factory: Callable[[Settings], Runtime] = build_runtime,
) -> FastAPI:
    """Create a single-worker application; startup failures block all serving."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        configure_logging()
        selected = settings or Settings.from_env()
        context = await asyncio.to_thread(runtime_factory, selected)
        application.state.runtime = context
        stop = asyncio.Event()
        worker = asyncio.create_task(projection_worker(context, stop))
        try:
            yield
        finally:
            stop.set()
            context.service.projection_requested.set()
            await worker
            await asyncio.to_thread(context.close)

    application = FastAPI(
        title="Experimental E4 portfolio API",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    application.add_middleware(BoundedRequestMiddleware)

    @application.exception_handler(ServiceError)
    async def service_error(request: Request, exc: ServiceError) -> JSONResponse:
        return JSONResponse({"error": exc.code}, status_code=exc.status)

    @application.exception_handler(RequestValidationError)
    async def validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Pydantic errors can include raw source values; return only field paths/types.
        errors = [
            {"location": list(error["loc"]), "type": error["type"]}
            for error in exc.errors()
        ]
        return JSONResponse(
            {"error": "invalid_request", "fields": errors}, status_code=422
        )

    @application.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse({"error": "http_error"}, status_code=exc.status_code)

    @application.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        LOGGER.error("backend_request_failed type=%s", type(exc).__name__)
        return JSONResponse({"error": "service_unavailable"}, status_code=503)

    @application.get("/health")
    def health() -> dict:
        return {"alive": True, "status": "experimental_portfolio_only"}

    application.include_router(router)
    application.include_router(dashboard_router)
    return application
