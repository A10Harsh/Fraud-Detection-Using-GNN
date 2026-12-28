"""Generate new Compose-only credentials without altering local service passwords."""

from __future__ import annotations

import os
import secrets
from pathlib import Path


def configure(directory: Path) -> None:
    """Create all secrets once. Refuse partial sets rather than rotate persisted DBs."""
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    if directory.is_symlink() or directory.stat().st_uid != os.getuid():
        raise RuntimeError("Compose secret directory must be owned by you")
    directory.chmod(0o700)
    names = ("api_key", "postgres_password", "neo4j_password", "neo4j_auth")
    present = [name for name in names if (directory / name).exists()]
    if len(present) == len(names):
        if any(
            (directory / name).is_symlink()
            or not (directory / name).is_file()
            or (directory / name).stat().st_uid != os.getuid()
            for name in names
        ):
            raise RuntimeError("Compose secrets must be regular files owned by you")
        print("Compose secrets already exist; credentials preserved.")
        return
    if present:
        raise RuntimeError(
            "Partial Compose secret set; recover missing files privately"
        )
    graph_password = secrets.token_urlsafe(32)
    values = (
        secrets.token_urlsafe(32),
        secrets.token_urlsafe(32),
        graph_password,
        "neo4j/" + graph_password,
    )
    for name, value in zip(names, values, strict=True):
        # Local file secrets must be readable by UID 10001 in Docker Desktop.
        # Parent 0700 protects their content on the host; Docker mounts files only.
        descriptor = os.open(
            directory / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644
        )
        os.fchmod(descriptor, 0o644)
        with os.fdopen(descriptor, "w") as stream:
            stream.write(value + "\n")
    print("Created isolated Compose credentials; no values displayed.")


if __name__ == "__main__":
    configure(Path(os.getenv("FRAUD_COMPOSE_SECRETS_DIR", "docker/secrets")))
