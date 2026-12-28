"""Launcher isolation, literal secret loading and failed-start cleanup."""

from __future__ import annotations

import fcntl
import importlib.util
import os
import signal
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, Mock

import pytest


@pytest.fixture
def launcher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location("local_app", "scripts/local_app.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "STATE", tmp_path)
    monkeypatch.setattr(module, "ENV", tmp_path / ".env")
    monkeypatch.setattr(module, "identity", lambda pid: "start-time")
    return module


def test_literal_environment_and_export_precedence(
    launcher: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / ".env"
    path.write_text("FRAUD_NEO4J_PASSWORD='$(touch should-not-exist); `literal`'\n")
    path.chmod(0o600)
    monkeypatch.delenv("FRAUD_NEO4J_PASSWORD", raising=False)
    launcher.load_environment(path)
    assert os.environ["FRAUD_NEO4J_PASSWORD"].startswith("$(touch")
    assert not Path("should-not-exist").exists()
    monkeypatch.setenv("FRAUD_NEO4J_PASSWORD", "exported")
    launcher.load_environment(path)
    assert os.environ["FRAUD_NEO4J_PASSWORD"] == "exported"


def test_reject_public_or_executable_environment(
    launcher: ModuleType, tmp_path: Path
) -> None:
    path = tmp_path / ".env"
    path.write_text("FRAUD_API_KEY=private\n")
    path.chmod(0o644)
    with pytest.raises(RuntimeError, match="chmod 600"):
        launcher.load_environment(path)
    path.chmod(0o600)
    path.write_text("export FRAUD_API_KEY=private\n")
    with pytest.raises(RuntimeError, match="Unsupported"):
        launcher.load_environment(path)


def test_configure_private_no_secret_output(
    launcher: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setenv("FRAUD_NEO4J_PASSWORD", "existing-'quoted-password")
    launcher.configure()
    assert launcher.ENV.stat().st_mode & 0o777 == 0o600
    assert "existing-" not in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="already exists"):
        launcher.configure()
    monkeypatch.delenv("FRAUD_NEO4J_PASSWORD")
    launcher.load_environment(launcher.ENV)
    assert os.environ["FRAUD_NEO4J_PASSWORD"] == "existing-'quoted-password"


def test_lease_prevents_duplicate_start(launcher: ModuleType) -> None:
    with (launcher.STATE / "lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="already starting"):
            launcher.supervise()
    assert not (launcher.STATE / "process.json").exists()


def test_failed_readiness_cleans_child_and_state(
    launcher: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    child = Mock()
    child.poll.return_value = None
    monkeypatch.setattr(launcher, "preflight", lambda: None)
    monkeypatch.setattr(launcher.socket, "socket", MagicMock())
    monkeypatch.setattr(launcher.subprocess, "Popen", Mock(return_value=child))
    monkeypatch.setattr(
        launcher, "wait_ready", Mock(side_effect=RuntimeError("failed"))
    )
    previous = signal.getsignal(signal.SIGTERM)
    previous_int = signal.getsignal(signal.SIGINT)
    try:
        with pytest.raises(RuntimeError, match="failed"):
            launcher.supervise()
    finally:
        signal.signal(signal.SIGTERM, previous)
        signal.signal(signal.SIGINT, previous_int)
    child.terminate.assert_called_once()
    child.wait.assert_called_once()
    assert not (launcher.STATE / "process.json").exists()
    assert not (launcher.STATE / "ready").exists()


def test_stop_refuses_reused_pid(
    launcher: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    (launcher.STATE / "process.json").write_text('{"pid": 123, "started": "old"}')
    kill = Mock()
    monkeypatch.setattr(launcher.os, "kill", kill)
    with pytest.raises(RuntimeError, match="Stale"):
        launcher.stop()
    kill.assert_not_called()


def test_stop_clears_dead_process_record(
    launcher: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    (launcher.STATE / "process.json").write_text('{"pid": 123, "started": "old"}')
    (launcher.STATE / "ready").touch()
    monkeypatch.setattr(launcher, "identity", lambda pid: "")
    launcher.stop()
    launcher.stop()
    assert not (launcher.STATE / "process.json").exists()
    assert not (launcher.STATE / "ready").exists()
