"""Authenticated HTTP boundary with safe messages and deterministic request keys."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass, field

import httpx


class APIError(Exception):
    def __init__(self, message: str, status: int | None = None) -> None:
        self.status = status
        super().__init__(message)


@dataclass(frozen=True)
class DashboardSettings:
    url: str
    key: str = field(repr=False)

    @classmethod
    def from_env(cls) -> DashboardSettings:
        url = os.getenv("FRAUD_API_URL", "http://127.0.0.1:8000").rstrip("/")
        key = os.environ.get("FRAUD_API_KEY", "")
        parsed = httpx.URL(url)
        if (
            parsed.scheme not in {"http", "https"}
            or parsed.username
            or parsed.password
            or len(key) < 32
        ):
            raise APIError(
                "Configure FRAUD_API_URL and a valid FRAUD_API_KEY "
                "on the dashboard server"
            )
        return cls(url, key)


class APIClient:
    def __init__(
        self, settings: DashboardSettings, transport: httpx.BaseTransport | None = None
    ) -> None:
        # HTTPX info logs include query strings, which may contain transaction IDs.
        logging.getLogger("httpx").setLevel(logging.WARNING)
        self.client = httpx.Client(
            base_url=settings.url,
            headers={"X-API-Key": settings.key},
            timeout=30,
            transport=transport,
            follow_redirects=False,
        )

    def request(
        self,
        method: str,
        path: str,
        *,
        params: dict | None = None,
        body: dict | None = None,
        key: str | None = None,
    ) -> dict:
        try:
            response = self.client.request(
                method,
                path,
                params=params,
                json=body,
                headers={"Idempotency-Key": key} if key else None,
            )
        except httpx.RequestError as exc:
            raise APIError(
                "Backend unavailable. Check the API process and server configuration."
            ) from exc
        if response.is_error:
            messages = {
                401: "API authentication failed.",
                409: (
                    "HTTP 409: late/tied transaction, duplicate ID or conflicting "
                    "idempotency key. Submit complete timestamp groups together."
                ),
                413: "Request exceeds the configured size or batch limit.",
                422: (
                    "Input validation failed. Check required fields, types "
                    "and chronological ordering."
                ),
                503: "Requested backend service or verified evidence is unavailable.",
            }
            message = messages.get(response.status_code, "Backend request failed.")
            if response.status_code == 422:
                try:
                    fields = response.json().get("fields", [])
                    locations = [
                        ".".join(map(str, item["location"])) for item in fields[:10]
                    ]
                    message += " Fields: " + ", ".join(locations)
                except (ValueError, KeyError, TypeError):
                    pass
            raise APIError(message, response.status_code)
        try:
            payload = response.json()
            if not isinstance(payload, dict):
                raise APIError("Backend returned an invalid response contract.")
            return payload
        except ValueError as exc:
            raise APIError("Backend returned an invalid response.") from exc

    def get(self, path: str, params: dict | None = None) -> dict:
        return self.request("GET", path, params=params)

    def score(self, records: list[dict]) -> dict:
        body = {"transactions": records, "timestamps_complete": True}
        key = (
            "dashboard-"
            + hashlib.sha256(
                json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
        )
        return self.request("POST", "/predictions/batch", body=body, key=key)

    def close(self) -> None:
        self.client.close()
