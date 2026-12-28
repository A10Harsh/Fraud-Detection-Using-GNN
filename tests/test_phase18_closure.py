"""Closure regressions for publishing, rollback, networking and file-secret handling."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml
from sqlalchemy import make_url

from test_containers import module


def publish_environment(monkeypatch: pytest.MonkeyPatch) -> object:
    publish = module("scripts/publish_images.py")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/fraud")
    monkeypatch.setenv("GITHUB_SHA", "a" * 40)
    monkeypatch.setenv("RELEASE_TAG", "")
    return publish


def test_failed_candidate_scan_prevents_every_registry_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    publish = publish_environment(monkeypatch)
    monkeypatch.setattr(publish, "digest", lambda reference: None)
    commands, scanned = [], []
    monkeypatch.setattr(
        publish.subprocess, "run", lambda args, **kw: commands.append(args)
    )

    def scan(reference: str, report: Path) -> None:
        scanned.append(reference)
        if len(scanned) == 4:
            raise RuntimeError("blocked candidate")

    monkeypatch.setattr(publish, "scan", scan)
    with pytest.raises(RuntimeError, match="blocked"):
        publish.main()
    assert len(scanned) == 4
    assert all("--load" in command for command in commands)
    assert not any(
        "--push" in command or command[:2] == ["docker", "push"] or "create" in command
        for command in commands
    )


def test_exact_scanned_images_are_pushed_without_rebuild(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    publish = publish_environment(monkeypatch)
    manifests, events = {}, []
    monkeypatch.setattr(publish, "digest", lambda reference: manifests.get(reference))

    def execute(command: list[str], **kwargs: object) -> None:
        events.append(("command", command))
        if command[:2] == ["docker", "push"]:
            manifests[command[2]] = (
                "sha256:" + hashlib.sha256(command[2].encode()).hexdigest()
            )
        if command[:4] == ["docker", "buildx", "imagetools", "create"]:
            reference = command[command.index("--tag") + 1]
            manifests[reference] = (
                "sha256:" + hashlib.sha256(reference.encode()).hexdigest()
            )

    monkeypatch.setattr(publish.subprocess, "run", execute)
    monkeypatch.setattr(
        publish, "scan", lambda ref, report: events.append(("scan", ref))
    )
    publish.main()
    scans = [value for kind, value in events if kind == "scan"]
    pushes = [
        value[2]
        for kind, value in events
        if kind == "command" and value[:2] == ["docker", "push"]
    ]
    assert len(scans) == len(pushes) == 6 and set(scans) == set(pushes)
    first_push = next(
        i
        for i, (kind, value) in enumerate(events)
        if kind == "command" and value[:2] == ["docker", "push"]
    )
    assert sum(kind == "scan" for kind, _ in events[:first_push]) == 6
    assert not any(
        kind == "command" and "build" in value for kind, value in events[first_push:]
    )


def test_registry_permission_failure_is_not_an_absent_tag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    publish = module("scripts/publish_images.py")
    monkeypatch.setattr(
        publish.subprocess,
        "run",
        lambda *args, **kwargs: Mock(returncode=1, stderr="permission denied"),
    )
    with pytest.raises(RuntimeError, match="Registry lookup failed"):
        publish.digest("ghcr.io/owner/fraud:sha-test")


def test_existing_sha_is_rescanned_on_both_architectures_before_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    publish = publish_environment(monkeypatch)
    monkeypatch.setenv("RELEASE_TAG", "v1.0.0")
    recorded = "sha256:" + "b" * 64
    monkeypatch.setattr(
        publish, "digest", lambda ref: None if ref.endswith("v1.0.0") else recorded
    )
    execute, scans = Mock(), []
    monkeypatch.setattr(publish.subprocess, "run", execute)

    def scan(reference: str, report: Path, platform: str) -> None:
        scans.append((reference, platform))
        if len(scans) == 2:
            raise RuntimeError("new advisory blocks immutable image")

    monkeypatch.setattr(publish, "scan", scan)
    with pytest.raises(RuntimeError, match="new advisory"):
        publish.main()
    assert [platform for ref, platform in scans] == ["linux/amd64", "linux/arm64"]
    assert all(ref.endswith("@" + recorded) for ref, platform in scans)
    execute.assert_not_called()


def test_metadata_failure_rolls_back_without_migrations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deploy = module("scripts/deploy_compose.py")
    old = {
        "FRAUD_API_IMAGE": "ghcr.io/owner/fraud-api@sha256:" + "a" * 64,
        "FRAUD_DASHBOARD_IMAGE": "ghcr.io/owner/fraud-dashboard@sha256:" + "b" * 64,
    }
    images = tmp_path / "images.env"
    original = "".join(f"{key}={value}\n" for key, value in old.items())
    images.write_text(original)
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/fraud")
    calls = []

    def execute(arguments: list[str], **kwargs: object) -> None:
        calls.append((arguments, kwargs["env"]["FRAUD_API_IMAGE"]))
        if "-c" in arguments:
            compile(arguments[-1], "deployment-health-probe", "exec")

    def fail(*args: object) -> None:
        raise OSError("metadata destination unavailable")

    monkeypatch.setattr(deploy.subprocess, "run", execute)
    monkeypatch.setattr(deploy, "record_images", fail)
    with pytest.raises(RuntimeError, match="restored"):
        deploy.deploy(
            tmp_path,
            "ghcr.io/owner/fraud-api@sha256:" + "c" * 64,
            "ghcr.io/owner/fraud-dashboard@sha256:" + "d" * 64,
        )
    assert images.read_text() == original
    ups = [args for args, selected in calls if "up" in args]
    assert len(ups) == 2 and all("--no-deps" in args for args in ups)
    assert all(args[-2:] == ["api", "dashboard"] for args in ups)
    assert sum("migrate" in args and "run" in args for args, _ in calls) == 1
    assert calls[-1][1] == old["FRAUD_API_IMAGE"]


def test_secret_spaces_are_preserved_and_symlinks_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = tmp_path / "password"
    secret.write_text("  a@b:/?  \n")
    monkeypatch.setenv("FRAUD_DATABASE_URL", "postgresql+psycopg:///test")
    monkeypatch.setenv("FRAUD_DATABASE_PASSWORD_FILE", str(secret))
    for key, value in {"HOST": "postgres", "USER": "fraud", "NAME": "test"}.items():
        monkeypatch.setenv("FRAUD_DATABASE_" + key, value)
    module("docker/entrypoint.py").load_secrets()
    assert make_url(os.environ["FRAUD_DATABASE_URL"]).password == "  a@b:/?  "
    directory = tmp_path / "secrets"
    configure = module("scripts/configure_compose.py").configure
    configure(directory)
    (directory / "api_key").unlink()
    (directory / "api_key").symlink_to(secret)
    with pytest.raises(RuntimeError, match="regular files"):
        configure(directory)


def test_scan_without_detected_package_targets_fails_closed(tmp_path: Path) -> None:
    scan = module("scripts/check_image_scan.py")
    for results in ([], [{"Target": "unknown"}]):
        path = tmp_path / "scan.json"
        path.write_text(json.dumps({"SchemaVersion": 2, "Results": results}))
        with pytest.raises(ValueError, match="Invalid Trivy"):
            scan.check(path)


def test_frontend_is_host_reachable_and_databases_are_private() -> None:
    compose = yaml.safe_load(Path("compose.yaml").read_text())
    assert compose["networks"]["data"]["internal"]
    assert not compose["networks"]["frontend"].get("internal", False)
    for name in ("api", "dashboard"):
        assert compose["services"][name]["ports"][0].startswith("127.0.0.1:")
    assert "ports" not in compose["services"]["postgres"]
    assert "ports" not in compose["services"]["neo4j"]
