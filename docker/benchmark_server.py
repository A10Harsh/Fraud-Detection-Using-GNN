"""Opt-in benchmark instrumentation; mounted only by the isolated load runner."""

from __future__ import annotations

import functools
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

BOOT = time.perf_counter()
LOCAL = threading.local()
OUTPUT = Path("/tmp/e4-benchmark.jsonl")
OUTPUT_LOCK = threading.Lock()


def emit(value: dict) -> None:
    """Write timing metadata only, never records, credentials or feature values."""
    with OUTPUT_LOCK, OUTPUT.open("a") as stream:
        stream.write(json.dumps(value) + "\n")


def timed(owner: object, name: str, metric: str) -> None:
    """Accumulate nested CPU-stage wall time in the active scoring request."""
    original = getattr(owner, name)

    @functools.wraps(original)
    def measured(*args: object, **kwargs: object) -> object:
        started = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            active = getattr(LOCAL, "active", None)
            if active is not None:
                active[metric] = (
                    active.get(metric, 0.0) + (time.perf_counter() - started) * 1000
                )
                if metric == "score_ms":
                    active["scored_at"] = time.perf_counter()

    setattr(owner, name, measured)


def main() -> None:
    """Start the same one-worker API with timing wrappers, unchanged safeguards."""
    sys.path.insert(0, "/app/docker")
    from entrypoint import load_secrets

    load_secrets()
    bundle = Path(os.environ["FRAUD_MODEL_BUNDLE"])
    with bundle.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != os.environ["FRAUD_BUNDLE_SHA256"]:
        raise RuntimeError("Benchmark bundle integrity failed")

    import uvicorn

    from fraud_detection.backend.app import create_app
    from fraud_detection.backend.graph import Neo4jGraph
    from fraud_detection.backend.runtime import build_runtime
    from fraud_detection.backend.service import InferenceService
    from fraud_detection.models.phase9a_standalone import StandaloneHGNN
    from fraud_detection.models.phase14_inference import E4InferenceEngine

    timed(E4InferenceEngine, "_features", "features_ms")
    timed(E4InferenceEngine, "_entities", "entities_ms")
    timed(E4InferenceEngine, "_sample_batch", "graph_extract_ms")
    timed(StandaloneHGNN, "forward", "forward_ms")
    timed(E4InferenceEngine, "score_batch", "score_ms")
    timed(InferenceService, "_persist_batch", "persist_prepare_ms")
    original_init = E4InferenceEngine.__init__
    startup = {"kind": "startup", "bundle_sha256": digest}

    @functools.wraps(original_init)
    def initialize(self: object, *args: object, **kwargs: object) -> None:
        started = time.perf_counter()
        original_init(self, *args, **kwargs)
        startup["model_load_ms"] = (time.perf_counter() - started) * 1000

    E4InferenceEngine.__init__ = initialize
    original_predict = InferenceService.predict

    @functools.wraps(original_predict)
    def predict(self: object, key: str, records: list[dict]) -> dict:
        active = {"kind": "request", "key": key, "rows": len(records)}
        LOCAL.active = active
        started = time.perf_counter()
        try:
            response = original_predict(self, key, records)
            active["status"] = 200
            return response
        except Exception as error:
            active["status"] = getattr(error, "status", 500)
            raise
        finally:
            ended = time.perf_counter()
            active["service_ms"] = (ended - started) * 1000
            scored = active.pop("scored_at", None)
            if scored is not None and active.get("status") == 200:
                # Includes ORM staging, graph payload construction and SQL commit.
                active["persistence_ms"] = (ended - scored) * 1000
            LOCAL.active = None
            emit(active)

    InferenceService.predict = predict
    original_sync = Neo4jGraph.synchronize

    @functools.wraps(original_sync)
    def synchronize(self: object, payload: dict) -> None:
        started = time.perf_counter()
        try:
            original_sync(self, payload)
        finally:
            emit(
                {
                    "kind": "neo4j_sync",
                    "rows": len(payload["transactions"]),
                    "duration_ms": (time.perf_counter() - started) * 1000,
                }
            )

    Neo4jGraph.synchronize = synchronize

    def build(settings: object) -> object:
        started = time.perf_counter()
        result = build_runtime(settings)
        startup["commit_wake_event"] = hasattr(result.service, "projection_requested")
        startup["runtime_build_ms"] = (time.perf_counter() - started) * 1000
        startup["process_to_runtime_ready_ms"] = (time.perf_counter() - BOOT) * 1000
        emit(startup)
        return result

    uvicorn.run(
        create_app(runtime_factory=build),
        host="0.0.0.0",
        port=8000,
        workers=1,
        access_log=False,
    )


if __name__ == "__main__":
    main()
