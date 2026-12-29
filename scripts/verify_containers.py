"""Verify an isolated Phase 18 stack and record bounded operational measurements."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path


def run(command: list[str], payload: str | None = None) -> str:
    """Return command output; no credential values are ever command arguments."""
    result = subprocess.run(
        command, input=payload, check=False, capture_output=True, text=True
    )
    if result.returncode:
        logs = Path("artifacts/phase18")
        logs.mkdir(parents=True, exist_ok=True)
        (logs / "last_command_failure.log").write_text(result.stdout + result.stderr)
        raise RuntimeError(
            "Container check failed; inspect artifacts/phase18/last_command_failure.log"
        )
    return result.stdout


def verify(project: str, private: bool, output: Path) -> None:
    """Start/restart/down only the named Compose project, retaining all volumes."""
    compose = [
        "docker",
        "compose",
        "--env-file",
        ".env.compose.example",
        "-p",
        project,
        "-f",
        "compose.yaml",
    ]
    if private:
        compose += ["-f", "compose.private.yaml"]
    started = time.perf_counter()
    try:
        run([*compose, "up", "-d", "--wait", "--wait-timeout", "300"])
        startup = time.perf_counter() - started
        print(f"Compose ready in {startup:.3f} seconds", flush=True)
        for service, action in (("api", "smoke"), ("dashboard", "pages")):
            print(
                run(
                    [
                        *compose,
                        "exec",
                        "-T",
                        service,
                        "python",
                        "docker/entrypoint.py",
                        action,
                    ]
                ),
                flush=True,
            )
        state = run([*compose, "exec", "-T", "api", "cat", "/tmp/fraud-smoke.json"])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.with_suffix(".smoke.json").write_text(state)
        # Full recreation verifies volume persistence and release of the writer lease.
        run([*compose, "down", "--timeout", "45"])
        run([*compose, "up", "-d", "--wait", "--wait-timeout", "300"])
        run(
            [
                *compose,
                "exec",
                "-T",
                "api",
                "python",
                "-c",
                "import sys; from pathlib import Path; "
                "Path('/tmp/fraud-smoke.json').write_text(sys.stdin.read())",
            ],
            payload=state,
        )
        print(
            "After full stack recreation:",
            run(
                [
                    *compose,
                    "exec",
                    "-T",
                    "api",
                    "python",
                    "docker/entrypoint.py",
                    "smoke",
                ]
            ),
            flush=True,
        )
        containers = run([*compose, "ps", "-q"]).split()
        memory = run(
            ["docker", "stats", "--no-stream", "--format", "{{json .}}", *containers]
        )
        sizes = run(
            [
                "docker",
                "image",
                "inspect",
                "--format",
                "{{.RepoTags}} {{.Size}}",
                os.getenv("FRAUD_API_IMAGE", "fraud-api:phase18-local"),
                os.getenv("FRAUD_DASHBOARD_IMAGE", "fraud-dashboard:phase18-local"),
            ]
        )
        report = {
            "project": project,
            "mode": "e4" if private else "synthetic",
            "startup_seconds": startup,
            "container_stats": [json.loads(row) for row in memory.splitlines()],
            "images": sizes.splitlines(),
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n")
        print("Verification and restart recovery passed; report:", output, flush=True)
    finally:
        run([*compose, "down", "--timeout", "45"])
        print("Stopped review stack; named volumes retained.", flush=True)


def verify_mlflow(project: str, output: Path) -> None:
    """Check optional tracking health and synthetic experiment restart persistence."""
    compose = [
        "docker",
        "compose",
        "--env-file",
        ".env.compose.example",
        "-p",
        project,
        "--profile",
        "mlflow",
    ]
    probe = """import json, urllib.request, urllib.error
url = 'http://127.0.0.1:5000'
name = 'Phase18SyntheticSmoke'
request = urllib.request.Request(url + '/api/2.0/mlflow/experiments/create',
    data=json.dumps({'name': name}).encode(),
    headers={'Content-Type': 'application/json'})
try:
    urllib.request.urlopen(request, timeout=15).read()
except urllib.error.HTTPError as error:
    if error.code != 400:
        raise
response = urllib.request.urlopen(url +
    '/api/2.0/mlflow/experiments/get-by-name?experiment_name=' + name, timeout=15)
print(json.load(response)['experiment']['experiment_id'])
"""
    try:
        run([*compose, "up", "-d", "--wait", "--wait-timeout", "300", "mlflow"])
        previous = run([*compose, "exec", "-T", "mlflow", "python", "-c", probe])
        run([*compose, "restart", "mlflow"])
        run([*compose, "up", "-d", "--wait", "--wait-timeout", "300", "mlflow"])
        assert (
            run([*compose, "exec", "-T", "mlflow", "python", "-c", probe]) == previous
        )
        container = run([*compose, "ps", "-q", "mlflow"]).strip()
        stats = run(
            ["docker", "stats", "--no-stream", "--format", "{{json .}}", container]
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps({"persistence": "passed", "stats": json.loads(stats)}, indent=2)
            + "\n"
        )
        print("MLflow health and synthetic experiment restart persistence passed")
    finally:
        run([*compose, "down", "--timeout", "45"])
        print("Stopped optional tracking review stack; volume retained")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default="fraud-phase18-review")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--private", action="store_true")
    mode.add_argument("--mlflow", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/phase18/container_verification.json"),
    )
    args = parser.parse_args()
    if args.mlflow:
        verify_mlflow(args.project, args.output)
    else:
        verify(args.project, args.private, args.output)
