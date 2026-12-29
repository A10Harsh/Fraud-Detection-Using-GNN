"""Owner-triggered rollout with health-gated image rollback; no provisioning."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import tempfile
from pathlib import Path


def validate_image(value: str) -> str:
    """Require a GHCR digest, never a moving tag or arbitrary shell expression."""
    if not re.fullmatch(r"ghcr\.io/[a-z0-9._/-]+@sha256:[0-9a-f]{64}", value):
        raise ValueError("Deployment images must be immutable GHCR digests")
    return value


def deploy(root: Path, api: str, dashboard: str) -> None:
    """Roll back application images on failure; never downgrade database schemas.

    The protected runner must already have versioned manifests, secrets, backups,
    the approved private bundle and images.env recording the previous digests.
    """
    images = root / "images.env"
    previous = dict(
        line.split("=", 1) for line in images.read_text().splitlines() if line
    )
    for key in ("FRAUD_API_IMAGE", "FRAUD_DASHBOARD_IMAGE"):
        validate_image(previous[key])
    if set(previous) != {"FRAUD_API_IMAGE", "FRAUD_DASHBOARD_IMAGE"}:
        raise ValueError("images.env must contain only the two approved image digests")
    repository = os.getenv("GITHUB_REPOSITORY", "").lower()
    if repository and (
        not api.startswith(f"ghcr.io/{repository}-api@")
        or not dashboard.startswith(f"ghcr.io/{repository}-dashboard@")
    ):
        raise ValueError("Deploy only this repository's published images")
    candidate = {
        "FRAUD_API_IMAGE": validate_image(api),
        "FRAUD_DASHBOARD_IMAGE": validate_image(dashboard),
    }
    command = [
        "docker",
        "compose",
        "--env-file",
        str(root / ".env.compose"),
        "--env-file",
        str(images),
        "-f",
        str(root / "compose.yaml"),
        "-f",
        str(root / "compose.private.yaml"),
    ]

    def run(arguments: list[str], selected: dict[str, str]) -> None:
        subprocess.run(
            [*command, *arguments],
            env={**os.environ, **selected},
            check=True,
            capture_output=True,
            text=True,
        )

    def healthy_graph(selected: dict[str, str]) -> None:
        # Probe through the authenticated API so invalid Neo4j credentials also fail.
        # The command contains key-file names only; no credential reaches argv/logs.
        probe = (
            "import os,urllib.request; from pathlib import Path; "
            r"key=Path(os.environ['FRAUD_API_KEY_FILE']).read_text()"
            r".removesuffix('\n').removesuffix('\r'); "
            "request=urllib.request.Request("
            "'http://127.0.0.1:8000/dashboard/graph/statistics',"
            "headers={'X-API-Key':key}); "
            "urllib.request.urlopen(request,timeout=30).read()"
        )
        run(["exec", "-T", "api", "python", "-c", probe], selected)

    # Verify shared services before downtime. Rollouts never recreate database
    # services or implicitly rerun migrations through application dependencies.
    run(["pull", "api", "dashboard", "migrate"], candidate)
    run(
        [
            "exec",
            "-T",
            "postgres",
            "pg_isready",
            "-U",
            "fraud",
            "-d",
            "fraud_detection",
        ],
        previous,
    )
    run(
        ["exec", "-T", "neo4j", "wget", "--quiet", "--spider", "http://localhost:7474"],
        previous,
    )
    application_up = [
        "up",
        "-d",
        "--no-build",
        "--no-deps",
        "--wait",
        "--wait-timeout",
        "300",
        "api",
        "dashboard",
    ]
    try:
        run(["stop", "api", "dashboard"], previous)
        run(["run", "--rm", "--no-deps", "migrate"], candidate)
        run(application_up, candidate)
        healthy_graph(candidate)
        record_images(images, candidate)
    except (subprocess.CalledProcessError, OSError):
        try:
            try:
                run(["stop", "api", "dashboard"], candidate)
            finally:
                run(application_up, previous)
                healthy_graph(previous)
        except subprocess.CalledProcessError:
            raise RuntimeError(
                "Rollback failed; keep traffic stopped and recover privately"
            ) from None
        raise RuntimeError(
            "Candidate failed; prior application digests restored. "
            "Review schema compatibility privately."
        ) from None
    print("Deployment health checks passed; immutable image selection recorded.")


def record_images(path: Path, selected: dict[str, str]) -> None:
    """Replace image metadata atomically; failed writes trigger application rollback."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, prefix=".images-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write("".join(f"{key}={value}\n" for key, value in selected.items()))
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--api", required=True)
    parser.add_argument("--dashboard", required=True)
    args = parser.parse_args()
    deploy(args.root.resolve(), args.api, args.dashboard)
