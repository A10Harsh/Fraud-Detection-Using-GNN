"""Translate file secrets to existing environment contracts, then replace PID 1."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path


def load_secrets() -> None:
    """Read only selected secret files; never log values or credential URLs."""
    for key in ("FRAUD_API_KEY", "FRAUD_NEO4J_PASSWORD"):
        path = os.getenv(key + "_FILE")
        if path:
            os.environ[key] = (
                Path(path).read_text().removesuffix("\n").removesuffix("\r")
            )
    password_file = os.getenv("FRAUD_DATABASE_PASSWORD_FILE")
    if password_file:
        from sqlalchemy import URL

        os.environ["FRAUD_DATABASE_URL"] = URL.create(
            "postgresql+psycopg",
            username=os.environ["FRAUD_DATABASE_USER"],
            password=Path(password_file)
            .read_text()
            .removesuffix("\n")
            .removesuffix("\r"),
            host=os.environ["FRAUD_DATABASE_HOST"],
            port=5432,
            database=os.environ["FRAUD_DATABASE_NAME"],
        ).render_as_string(hide_password=False)


def main() -> None:
    action = sys.argv[1]
    try:
        load_secrets()
        if action in {"health-api", "health-dashboard"}:
            import httpx

            url = (
                "http://127.0.0.1:8000/ready"
                if action == "health-api"
                else "http://127.0.0.1:8501/_stcore/health"
            )
            response = httpx.get(
                url, headers={"X-API-Key": os.environ["FRAUD_API_KEY"]}, timeout=3
            )
            response.raise_for_status()
            return
        if action == "api" and os.getenv("FRAUD_INFERENCE_MODE", "e4") == "e4":
            expected = os.environ["FRAUD_BUNDLE_SHA256"]
            with Path(os.environ["FRAUD_MODEL_BUNDLE"]).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError("Bundle digest mismatch")
        commands = {
            "api": [
                "uvicorn",
                "fraud_detection.backend.app:create_app",
                "--factory",
                "--host",
                "0.0.0.0",
                "--port",
                "8000",
                "--workers",
                "1",
                "--no-access-log",
            ],
            "dashboard": [
                "streamlit",
                "run",
                "src/fraud_detection/dashboard/app.py",
                "--server.address",
                "0.0.0.0",
                "--server.port",
                "8501",
            ],
            "migrate": ["alembic", "-c", "alembic_backend.ini", "upgrade", "head"],
            "smoke": ["python", "docker/smoke.py", *sys.argv[2:]],
            "pages": ["python", "docker/check_pages.py"],
        }
        os.execvp(commands[action][0], commands[action])
    except Exception as exc:
        print(
            f"Container {action} failed ({type(exc).__name__}); "
            "check configuration privately",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
