"""Synthetic DVC dependency tests for the train-only feature stage graph."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DVC = Path(sys.executable).with_name("dvc")


def _run(root: Path, *args: str) -> str:
    env = {
        **os.environ,
        "DVC_SITE_CACHE_DIR": str(root / "site_cache"),
        "PATH": f"{Path(sys.executable).parent}:{os.environ.get('PATH', '')}",
    }
    result = subprocess.run(
        [str(DVC), *args],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_repository_feature_stage_dependencies() -> None:
    stages = yaml.safe_load((ROOT / "dvc.yaml").read_text())["stages"]
    assert list(stages)[-3:] == [
        "fit_preprocessing",
        "historical_features",
        "model_features",
    ]
    fit = stages["fit_preprocessing"]
    history = stages["historical_features"]
    model = stages["model_features"]
    assert "data/splits/train.parquet" in fit["deps"]
    assert "data/splits/train.parquet" in history["deps"]
    assert "data/splits/split_metrics.json" in fit["deps"]
    assert "data/splits/split_metrics.json" in history["deps"]
    assert "configs/features/preprocessing.yaml" in fit["deps"]
    assert "configs/features/historical.yaml" in history["deps"]
    assert "configs/features/model_features.yaml" in model["deps"]
    assert set(fit["outs"]) <= set(model["deps"])
    assert set(history["outs"]) <= set(model["deps"])
    assert "artifacts/feature_engineering/model_features" in model["outs"]
    assert not any(
        "validation" in dep or "/test" in dep
        for stage in (fit, history, model)
        for dep in stage["deps"]
    )


def test_isolated_dvc_reproduction_and_selective_invalidation(tmp_path: Path) -> None:
    _run(tmp_path, "init", "--no-scm")
    (tmp_path / "train.txt").write_text("synthetic training rows\n")
    for name in ("fit", "history", "model"):
        (tmp_path / f"{name}.cfg").write_text(f"{name}=1\n")
    (tmp_path / "runner.py").write_text(
        """import hashlib, pathlib, sys
root = pathlib.Path('.')
stage = sys.argv[1]
inputs = {'fit': ['train.txt', 'fit.cfg'],
          'history': ['train.txt', 'history.cfg'],
          'model': ['fitted.txt', 'history.txt', 'model.cfg']}[stage]
payload = '|'.join((root / name).read_text() for name in inputs)
(root / {'fit': 'fitted.txt', 'history': 'history.txt',
         'model': 'matrix.txt'}[stage]).write_text(
    hashlib.sha256(payload.encode()).hexdigest() + '\\n')
with (root / 'events.log').open('a') as stream:
    stream.write(stage + '\\n')
"""
    )
    fixture = {
        "stages": {
            "fit_preprocessing": {
                "cmd": "python runner.py fit",
                "deps": ["train.txt", "fit.cfg", "runner.py"],
                "outs": ["fitted.txt"],
            },
            "historical_features": {
                "cmd": "python runner.py history",
                "deps": ["train.txt", "history.cfg", "runner.py"],
                "outs": ["history.txt"],
            },
            "model_features": {
                "cmd": "python runner.py model",
                "deps": ["fitted.txt", "history.txt", "model.cfg", "runner.py"],
                "outs": ["matrix.txt"],
            },
        }
    }
    (tmp_path / "dvc.yaml").write_text(yaml.safe_dump(fixture))
    _run(tmp_path, "repro")
    first = [
        _hash(tmp_path / name) for name in ("fitted.txt", "history.txt", "matrix.txt")
    ]
    assert (tmp_path / "events.log").read_text().splitlines() == [
        "fit",
        "history",
        "model",
    ]
    _run(tmp_path, "repro", "--force")
    assert first == [
        _hash(tmp_path / name) for name in ("fitted.txt", "history.txt", "matrix.txt")
    ]
    (tmp_path / "events.log").write_text("")
    assert "didn't change" in _run(tmp_path, "repro")
    assert not (tmp_path / "events.log").read_text()
    (tmp_path / "model.cfg").write_text("model=2\n")
    _run(tmp_path, "repro")
    assert (tmp_path / "events.log").read_text().splitlines() == ["model"]
    (tmp_path / "events.log").write_text("")
    (tmp_path / "history.cfg").write_text("history=2\n")
    _run(tmp_path, "repro")
    assert (tmp_path / "events.log").read_text().splitlines() == ["history", "model"]
    (tmp_path / "events.log").write_text("")
    (tmp_path / "fit.cfg").write_text("fit=2\n")
    _run(tmp_path, "repro")
    assert (tmp_path / "events.log").read_text().splitlines() == ["fit", "model"]
