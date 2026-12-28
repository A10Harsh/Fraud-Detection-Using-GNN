"""Private local process supervision; never imports data or changes frozen models."""

from __future__ import annotations

import argparse
import fcntl
import getpass
import importlib.util
import json
import os
import secrets
import shlex
import signal
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "artifacts/local"
ENV = ROOT / ".env"
DEFAULTS = {
    "FRAUD_DATABASE_URL": "postgresql+psycopg:///fraud_detection",
    "FRAUD_MODEL_BUNDLE": "artifacts/phase14/e4_inference_bundle.zip",
    "FRAUD_MODEL_VERSION": "E4_Experimental_Candidate/2",
    "FRAUD_FEATURE_AVAILABILITY": "configs/api/feature_availability.yaml",
    "FRAUD_NEO4J_URI": "bolt://127.0.0.1:7687",
    "FRAUD_NEO4J_USER": "neo4j",
    "FRAUD_NEO4J_DATABASE": "neo4j",
    "FRAUD_API_URL": "http://127.0.0.1:8000",
    "OMP_NUM_THREADS": "1",
}


def load_environment(path: Path = ENV) -> None:
    """Read literal shell-quoted assignments, without executing shell code.

    Existing exported variables take precedence. Reject files readable by others.
    """
    if not path.exists():
        return
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
        raise RuntimeError("Local environment must be a regular file owned by you")
    if stat.S_IMODE(info.st_mode) & 0o077:
        raise RuntimeError("Run chmod 600 .env before starting")
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, separator, value = line.partition("=")
        if not separator or key not in {
            *DEFAULTS,
            "FRAUD_API_KEY",
            "FRAUD_NEO4J_PASSWORD",
        }:
            raise RuntimeError("Unsupported local environment assignment")
        words = shlex.split(value, comments=True)
        if len(words) != 1:
            raise RuntimeError(
                "Local environment values must be literal quoted strings"
            )
        os.environ.setdefault(key, words[0])


def configure() -> None:
    """Create an owner-only file; reuse the existing Neo4j password, never reset it."""
    if ENV.exists():
        raise RuntimeError(".env already exists; edit it privately instead")
    password = os.getenv("FRAUD_NEO4J_PASSWORD") or getpass.getpass(
        "Existing Neo4j password (hidden): "
    )
    if not password or "\n" in password or "\r" in password:
        raise RuntimeError("A nonempty single-line Neo4j password is required")
    values = {
        **{key: os.getenv(key, value) for key, value in DEFAULTS.items()},
        "FRAUD_API_KEY": os.getenv("FRAUD_API_KEY") or secrets.token_urlsafe(32),
        "FRAUD_NEO4J_PASSWORD": password,
    }
    if any("\n" in value or "\r" in value for value in values.values()):
        raise RuntimeError("Local environment values must be single-line strings")
    descriptor = os.open(ENV, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        stream.write("# Private local configuration. Never commit.\n")
        for key, value in values.items():
            stream.write(f"{key}={shlex.quote(value)}\n")
    print("Created private .env (0600); no credentials displayed.")


def run_quiet(arguments: list[str]) -> None:
    """Suppress dependency diagnostics that could contain connection credentials."""
    result = subprocess.run(arguments, capture_output=True, check=False, timeout=30)
    if result.returncode:
        raise RuntimeError(
            f"{Path(arguments[0]).name} check failed; verify local setup"
        )


def preflight() -> None:
    """Check existing services without creating databases or importing graph data."""
    from neo4j import GraphDatabase
    from sqlalchemy import create_engine, text

    from fraud_detection.backend.config import Settings

    if not all(os.getenv(key) for key in ("FRAUD_API_KEY", "FRAUD_NEO4J_PASSWORD")):
        raise RuntimeError("Run .venv/bin/python scripts/local_app.py configure first")
    settings = Settings.from_env()
    for name in ("uvicorn", "streamlit", "alembic", "torch", "polars", "pyvis"):
        if importlib.util.find_spec(name) is None:
            raise RuntimeError("Install locked backend and dashboard dependency groups")
    if os.environ["FRAUD_API_URL"] != DEFAULTS["FRAUD_API_URL"]:
        raise RuntimeError(
            "Local launcher requires FRAUD_API_URL=http://127.0.0.1:8000"
        )
    for path in (settings.bundle, settings.availability):
        if not path.is_file():
            raise RuntimeError("Frozen bundle or feature availability file is missing")
    run_quiet(["docker", "info", "--format", "{{.ServerVersion}}"])
    result = subprocess.run(
        ["docker", "inspect", "--format", "{{.State.Running}}", "fraud-neo4j"],
        capture_output=True,
        check=True,
        text=True,
        timeout=30,
    )
    if result.stdout.strip() != "true":
        run_quiet(["docker", "start", "fraud-neo4j"])
    engine = create_engine(settings.database_url, connect_args={"connect_timeout": 5})
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    finally:
        engine.dispose()
    # Container startup can precede Bolt readiness; allow a bounded warm-up.
    with GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
        connection_timeout=3,
    ) as driver:
        for attempt in range(30):
            try:
                driver.execute_query("RETURN 1", database_=settings.neo4j_database)
                break
            except Exception:
                if attempt == 29:
                    raise RuntimeError("Neo4j connectivity failed") from None
                time.sleep(1)
    run_quiet(
        [
            sys.executable,
            "-m",
            "alembic",
            "-c",
            "alembic_backend.ini",
            "upgrade",
            "head",
        ]
    )


def identity(pid: int) -> str:
    """Use process start time to avoid signaling a reused PID."""
    result = subprocess.run(
        ["ps", "-p", str(pid), "-o", "lstart="],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip()


def healthy(path: str) -> bool:
    import httpx

    try:
        response = httpx.get(
            "http://127.0.0.1:8000" + path,
            headers={"X-API-Key": os.environ["FRAUD_API_KEY"]},
            timeout=2,
        )
        return response.status_code == 200
    except httpx.HTTPError:
        return False


def wait_ready(process: subprocess.Popen, dashboard: bool = False) -> None:
    import httpx

    deadline = time.monotonic() + 120
    while time.monotonic() < deadline and process.poll() is None:
        if dashboard:
            try:
                if (
                    httpx.get(
                        "http://127.0.0.1:8501/_stcore/health", timeout=2
                    ).status_code
                    == 200
                ):
                    return
            except httpx.HTTPError:
                pass
        elif healthy("/ready"):
            return
        time.sleep(0.5)
    raise RuntimeError("Application readiness failed; inspect private application logs")


def supervise() -> None:
    """Hold the launcher lease, supervise both children and clean up on any failure."""
    children = []
    with (STATE / "lease").open("a") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(
                "Local application is already starting or running"
            ) from None
        (STATE / "process.json").write_text(
            json.dumps({"pid": os.getpid(), "started": identity(os.getpid())})
        )

        def terminate(signum: int, frame: object) -> None:
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, terminate)
        signal.signal(signal.SIGINT, terminate)
        try:
            for port in (8000, 8501):
                with socket.socket() as listener:
                    try:
                        listener.bind(("127.0.0.1", port))
                    except OSError:
                        raise RuntimeError(
                            f"Port {port} is occupied; no process was stopped"
                        ) from None
            preflight()
            commands = [
                [
                    "-m",
                    "uvicorn",
                    "fraud_detection.backend.app:create_app",
                    "--factory",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8000",
                    "--workers",
                    "1",
                    "--no-access-log",
                ],
                [
                    "-m",
                    "streamlit",
                    "run",
                    "src/fraud_detection/dashboard/app.py",
                    "--server.address",
                    "127.0.0.1",
                    "--server.port",
                    "8501",
                ],
            ]
            for index, command in enumerate(commands):
                environment = os.environ.copy()
                if index:
                    # Dashboard only needs API access, never database credentials.
                    environment = {
                        k: v
                        for k, v in environment.items()
                        if not k.startswith("FRAUD_")
                        or k in {"FRAUD_API_KEY", "FRAUD_API_URL"}
                    }
                with (STATE / ("dashboard.log" if index else "api.log")).open(
                    "a"
                ) as log:
                    child = subprocess.Popen(
                        [sys.executable, *command],
                        env=environment,
                        stdout=log,
                        stderr=log,
                    )
                children.append(child)
                wait_ready(child, dashboard=bool(index))
            (STATE / "ready").touch()
            while all(child.poll() is None for child in children):
                time.sleep(1)
            raise RuntimeError(
                "An application process exited; both applications were stopped"
            )
        finally:
            for child in reversed(children):
                if child.poll() is None:
                    child.terminate()
            for child in children:
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            (STATE / "ready").unlink(missing_ok=True)
            (STATE / "process.json").unlink(missing_ok=True)


def stop() -> None:
    """Stop only the leased supervisor; leave PostgreSQL and Neo4j untouched."""
    path = STATE / "process.json"
    if not path.exists():
        print("Local applications are already stopped.")
        return
    record = json.loads(path.read_text())
    try:
        started = identity(record["pid"])
        if not started:
            path.unlink(missing_ok=True)
            (STATE / "ready").unlink(missing_ok=True)
            print("Local applications are already stopped.")
            return
        if started != record["started"]:
            raise RuntimeError("Stale process record; no process was stopped")
        os.kill(record["pid"], signal.SIGTERM)
    except ProcessLookupError:
        path.unlink(missing_ok=True)
        return
    for _ in range(50):
        if not path.exists():
            print("Stopped local applications; shared databases remain running.")
            return
        time.sleep(1)
    raise RuntimeError("Shutdown timed out; inspect private launcher log")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "stop", "supervise", "configure"))
    args = parser.parse_args()
    os.chdir(ROOT)
    os.umask(0o077)
    STATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        if args.action == "configure":
            configure()
            return
        if args.action == "stop":
            stop()
            return
        load_environment()
        for key, value in DEFAULTS.items():
            os.environ.setdefault(key, value)
        if args.action == "supervise":
            supervise()
            return
        if (STATE / "process.json").exists():
            record = json.loads((STATE / "process.json").read_text())
            if identity(record["pid"]) == record["started"]:
                if (STATE / "ready").exists() and healthy("/ready"):
                    print("Local applications are already running.")
                    return
                raise RuntimeError(
                    "Local application is starting; inspect launcher.log"
                )
            (STATE / "process.json").unlink()
        (STATE / "ready").unlink(missing_ok=True)
        with (STATE / "launcher.log").open("a") as log:
            process = subprocess.Popen(
                [sys.executable, __file__, "supervise"],
                stdout=log,
                stderr=log,
                start_new_session=True,
            )
        try:
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline and process.poll() is None:
                if (STATE / "ready").exists():
                    print(
                        "API: http://127.0.0.1:8000\n"
                        "Dashboard: http://127.0.0.1:8501\n"
                        f"Private logs: {STATE}\nStop: ./scripts/stop_local.sh"
                    )
                    return
                time.sleep(0.5)
            raise RuntimeError("Startup failed; inspect artifacts/local/launcher.log")
        except BaseException:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=50)
            raise

    except KeyboardInterrupt:
        return
    except Exception as exc:
        # Dependency exceptions may embed URLs/passwords. Never print their values.
        message = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
        print(f"Local application: {message}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
