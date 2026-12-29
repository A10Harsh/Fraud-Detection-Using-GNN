"""Serving isolation, file secrets, synthetic replay and deployment safety contracts."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tomllib
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest
from sqlalchemy import make_url

from fraud_detection.backend.config import Settings, validate_availability
from fraud_detection.backend.demo import synthetic_records
from fraud_detection.backend.service import InferenceService
from fraud_detection.backend.synthetic import SOURCE_COLUMNS, synthetic_engine
from fraud_detection.models.phase9a_standalone import ENTITIES
from test_backend import Database

pytest_plugins = ["test_backend"]


def module(path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    assert spec and spec.loader
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_cpu_serving_lock_excludes_training_dependencies() -> None:
    lock = tomllib.loads(Path("docker/runtime/uv.lock").read_text())
    names = {package["name"] for package in lock["package"]}
    assert not any(name.startswith(("nvidia-", "cuda-")) for name in names)
    assert not names & {
        "xgboost",
        "torch-geometric",
        "matplotlib",
        "mlflow",
        "optuna",
        "dvc",
        "polars",
        "polars-runtime-32",
        "scikit-learn",
        "scipy",
        "joblib",
        "threadpoolctl",
    }
    torch = next(package for package in lock["package"] if package["name"] == "torch")
    assert torch["source"]["registry"] == "https://download.pytorch.org/whl/cpu"
    assert torch["version"].startswith("2.15.0")


def test_file_secrets_preserve_reserved_characters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    secret = tmp_path / "password"
    secret.write_text("a@b:/?#'quoted\n")
    monkeypatch.setenv("FRAUD_DATABASE_URL", "postgresql+psycopg:///test")
    monkeypatch.setenv("FRAUD_API_KEY", "test-only")
    monkeypatch.setenv("FRAUD_API_KEY_FILE", str(secret))
    monkeypatch.setenv("FRAUD_DATABASE_PASSWORD_FILE", str(secret))
    monkeypatch.setenv("FRAUD_DATABASE_HOST", "postgres")
    monkeypatch.setenv("FRAUD_DATABASE_USER", "fraud")
    monkeypatch.setenv("FRAUD_DATABASE_NAME", "test")
    module("docker/entrypoint.py").load_secrets()
    assert make_url(os.environ["FRAUD_DATABASE_URL"]).password == "a@b:/?#'quoted"
    assert not capsys.readouterr().out


def test_wrong_bundle_digest_blocks_exec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    entrypoint = module("docker/entrypoint.py")
    monkeypatch.setattr(entrypoint, "load_secrets", lambda: None)
    bundle = tmp_path / "bundle.zip"
    bundle.write_bytes(b"tampered")
    monkeypatch.setenv("FRAUD_MODEL_BUNDLE", str(bundle))
    monkeypatch.setenv("FRAUD_BUNDLE_SHA256", "0" * 64)
    monkeypatch.setenv("FRAUD_INFERENCE_MODE", "e4")
    monkeypatch.setattr(sys, "argv", ["entrypoint", "api"])
    execute = Mock()
    monkeypatch.setattr(entrypoint.os, "execvp", execute)
    with pytest.raises(SystemExit):
        entrypoint.main()
    execute.assert_not_called()
    assert "tampered" not in capsys.readouterr().err


def test_compose_credentials_are_separate_and_idempotent(tmp_path: Path) -> None:
    configure = module("scripts/configure_compose.py").configure
    previous_mask = os.umask(0o077)
    try:
        configure(tmp_path)
    finally:
        os.umask(previous_mask)
    assert (tmp_path / "api_key").stat().st_mode & 0o777 == 0o644
    first = (tmp_path / "neo4j_password").read_bytes()
    configure(tmp_path)
    assert (tmp_path / "neo4j_password").read_bytes() == first
    assert tmp_path.stat().st_mode & 0o777 == 0o700
    (tmp_path / "api_key").unlink()
    with pytest.raises(RuntimeError, match="Partial"):
        configure(tmp_path)
    assert (tmp_path / "neo4j_password").read_bytes() == first


def test_explicit_synthetic_mode_does_not_read_bundle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FRAUD_DATABASE_URL", "postgresql+psycopg:///test")
    monkeypatch.setenv("FRAUD_API_KEY", "a" * 32)
    monkeypatch.setenv("FRAUD_NEO4J_PASSWORD", "test-only")
    monkeypatch.setenv("FRAUD_INFERENCE_MODE", "synthetic")
    assert Settings.from_env().inference_mode == "synthetic"
    monkeypatch.setenv("FRAUD_INFERENCE_MODE", "unknown")
    with pytest.raises(ValueError, match="e4 or synthetic"):
        Settings.from_env()


def test_synthetic_replay_review_and_tied_group(database: Database) -> None:
    availability = validate_availability(
        Path("configs/api/feature_availability.yaml"), SOURCE_COLUMNS
    )
    engine = synthetic_engine()
    assert tuple(SOURCE_COLUMNS) == ENTITIES
    current = InferenceService(engine, database, "b" * 64, availability)
    current.recover()
    records = synthetic_records(100, 3, 2)
    records[1]["TransactionAmt"] = 1000.0
    response = current.predict("synthetic-container", records)
    assert [r["review_recommended"] for r in response["predictions"]] == [False, True]
    assert current.predict("synthetic-container", records) == response
    replay = InferenceService(synthetic_engine(), database, "b" * 64, availability)
    replay.recover()
    assert replay.predict("synthetic-container", records) == response
    assert replay.engine.model_version == "SyntheticDemo/v1"


def test_release_tag_is_never_overwritten(monkeypatch: pytest.MonkeyPatch) -> None:
    publish = module("scripts/publish_images.py")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/fraud")
    monkeypatch.setenv("GITHUB_SHA", "a" * 40)
    monkeypatch.setenv("RELEASE_TAG", "v1.0.0")
    monkeypatch.setattr(
        publish, "digest", lambda ref: "old" if ref.endswith("v1.0.0") else "new"
    )
    execute = Mock()
    monkeypatch.setattr(publish.subprocess, "run", execute)
    with pytest.raises(RuntimeError, match="already exists"):
        publish.main()
    execute.assert_not_called()


def test_deployment_only_accepts_immutable_ghcr_images() -> None:
    deploy = module("scripts/deploy_compose.py")
    for value in (
        "ghcr.io/owner/fraud:latest",
        "$(echo private)",
        "other.io/image@sha256:" + "a" * 64,
    ):
        with pytest.raises(ValueError):
            deploy.validate_image(value)
    assert deploy.validate_image("ghcr.io/owner/fraud@sha256:" + "a" * 64)


def test_compose_preserves_native_resources() -> None:
    import yaml

    compose = yaml.safe_load(Path("compose.yaml").read_text())
    assert not any(
        "external" in value or "name" in value
        for value in compose["volumes"].values()
        if value
    )
    assert compose["networks"]["data"]["internal"]
    assert compose["services"]["api"]["tmpfs"] == ["/tmp:rw,noexec,nosuid,size=128m"]
    assert (
        compose["services"]["api"]["depends_on"]["migrate"]["condition"]
        == "service_completed_successfully"
    )
    assert compose["services"]["dashboard"]["secrets"] == ["api_key"]
    assert "historical_import" not in Path("compose.yaml").read_text()
    assert (
        compose["services"]["api"]["environment"]["FRAUD_INFERENCE_MODE"] == "synthetic"
    )


def test_failed_deployment_restores_previous_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    deployment = module("scripts/deploy_compose.py")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/fraud")
    old_api = "ghcr.io/owner/fraud-api@sha256:" + "a" * 64
    old_dashboard = "ghcr.io/owner/fraud-dashboard@sha256:" + "b" * 64
    new_api = "ghcr.io/owner/fraud-api@sha256:" + "c" * 64
    new_dashboard = "ghcr.io/owner/fraud-dashboard@sha256:" + "d" * 64
    images = tmp_path / "images.env"
    original = f"FRAUD_API_IMAGE={old_api}\nFRAUD_DASHBOARD_IMAGE={old_dashboard}\n"
    images.write_text(original)
    calls = []

    def execute(arguments: list[str], **kwargs: object) -> None:
        environment = kwargs["env"]
        assert isinstance(environment, dict)
        selected = environment["FRAUD_API_IMAGE"]
        calls.append((arguments, selected))
        if "--wait" in arguments and selected == new_api:
            raise subprocess.CalledProcessError(1, arguments)

    monkeypatch.setattr(deployment.subprocess, "run", execute)
    with pytest.raises(RuntimeError, match="restored"):
        deployment.deploy(tmp_path, new_api, new_dashboard)
    rollbacks = [
        arguments
        for arguments, selected in calls
        if selected == old_api and "up" in arguments
    ]
    assert rollbacks and "--no-deps" in rollbacks[-1]
    assert rollbacks[-1][-2:] == ["api", "dashboard"]
    assert not any("migrate" in arguments for arguments in rollbacks)
    assert images.read_text() == original
    assert not any("downgrade" in arguments for arguments, _ in calls)


@pytest.mark.parametrize(
    ("severity", "fixed", "blocks"),
    [("HIGH", "", False), ("HIGH", "2.0", True), ("CRITICAL", "", True)],
)
def test_scan_policy_reports_unfixed_and_blocks_critical(
    tmp_path: Path,
    severity: str,
    fixed: str,
    blocks: bool,
    capsys: pytest.CaptureFixture,
) -> None:
    scan = module("scripts/check_image_scan.py")
    report = tmp_path / "scan.json"
    report.write_text(
        json.dumps(
            {
                "SchemaVersion": 2,
                "Results": [
                    {
                        "Class": "os-pkgs",
                        "Vulnerabilities": [
                            {
                                "Severity": severity,
                                "FixedVersion": fixed,
                            }
                        ],
                    }
                ],
            }
        )
    )
    if blocks:
        with pytest.raises(RuntimeError, match="block"):
            scan.check(report)
    else:
        scan.check(report)
        assert "OPEN" in capsys.readouterr().out


def test_invalid_scan_report_does_not_pass(tmp_path: Path) -> None:
    report = tmp_path / "empty.json"
    report.write_text("{}")
    with pytest.raises(ValueError, match="Invalid Trivy"):
        module("scripts/check_image_scan.py").check(report)


def test_serving_imports_without_offline_dependencies(tmp_path: Path) -> None:
    """Block optional packages even in the full native test environment."""
    import subprocess

    probe = """import sys, importlib.abc
class BlockOffline(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'polars', 'sklearn', 'scipy'}:
            raise AssertionError('Offline dependency imported: ' + fullname)
sys.meta_path.insert(0, BlockOffline())
from pathlib import Path
import numpy as np
from fraud_detection.backend.app import create_app
from fraud_detection.backend.performance import performance_report
from fraud_detection.models.phase9bc_metrics import apply_calibrator
from fraud_detection.models.phase14_inference import E4InferenceEngine
assert not performance_report(Path(sys.argv[1]))['available']
result = apply_calibrator({'method': 'platt', 'coefficient': 1., 'intercept': 0.},
                          np.array([0.]), np.array([0.5]))
assert result.tolist() == [0.5]
"""
    subprocess.run([sys.executable, "-c", probe, str(tmp_path)], check=True)


def test_container_offline_evidence_is_explicitly_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fraud_detection.backend import performance

    evidence = tmp_path / "models/phase9bc/evaluation/summary.json"
    evidence.parent.mkdir(parents=True)
    evidence.write_text("{}")
    monkeypatch.setattr(performance.importlib.util, "find_spec", lambda name: None)
    result = performance.performance_report(tmp_path)
    assert not result["available"]
    assert "native environment" in result["reason"]
