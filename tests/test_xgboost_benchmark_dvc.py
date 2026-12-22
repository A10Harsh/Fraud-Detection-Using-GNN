"""Small CPU DVC smoke graph for benchmark stage ordering and stable outputs."""

from __future__ import annotations

import hashlib
import os
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

DVC = Path(sys.executable).with_name("dvc")


def _run(root: Path, *args: str) -> str:
    env = {
        **os.environ,
        "DVC_SITE_CACHE_DIR": str(root / "site_cache"),
        "PATH": f"{Path(sys.executable).parent}:{os.environ.get('PATH', '')}",
    }
    return subprocess.run(
        [str(DVC), *args],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_synthetic_xgboost_dvc_reproduction(tmp_path: Path) -> None:
    _run(tmp_path, "init", "--no-scm")
    (tmp_path / "benchmark.cfg").write_text("rounds=8\n")
    (tmp_path / "runner.py").write_text(
        """import hashlib, json, pathlib, sys
import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score
root = pathlib.Path('.')
stage = sys.argv[1]
if stage == 'validation':
    rows = [{'id': i, 'offset': i // 2, 'label': int(i % 5 == 0),
             'amount': float(i % 7)} for i in range(40)]
    (root / 'validation.json').write_text(json.dumps(rows, sort_keys=True))
elif stage == 'train':
    rows = json.loads((root / 'validation.json').read_text())
    x = np.array([[r['amount']] for r in rows], dtype=float)
    y = np.array([r['label'] for r in rows])
    rounds = int((root / 'benchmark.cfg').read_text().split('=')[1])
    model = xgb.train({'objective':'binary:logistic','tree_method':'hist',
                       'device':'cpu','nthread':2,'seed':42},
                      xgb.DMatrix(x, label=y, feature_names=['amount_raw']),
                      num_boost_round=rounds)
    model.save_model('model.json')
    (root / 'training_record.json').write_text(json.dumps({
        'model_sha256': hashlib.sha256((root / 'model.json').read_bytes()).hexdigest(),
        'rounds': rounds}, sort_keys=True))
else:
    rows = json.loads((root / 'validation.json').read_text())
    record = json.loads((root / 'training_record.json').read_text())
    model_hash = hashlib.sha256((root / 'model.json').read_bytes()).hexdigest()
    assert model_hash == record['model_sha256']
    model = xgb.Booster(model_file='model.json')
    x = np.array([[r['amount']] for r in rows], dtype=float)
    y = np.array([r['label'] for r in rows])
    p = model.predict(xgb.DMatrix(x, feature_names=['amount_raw']))
    (root / 'metrics.json').write_text(json.dumps({'average_precision':
        float(average_precision_score(y, p))}, sort_keys=True))
    (root / 'manifest.json').write_text(json.dumps(record, sort_keys=True))
with (root / 'events.log').open('a') as stream:
    stream.write(stage + '\\n')
"""
    )
    python = shlex.quote(sys.executable)
    fixture = {
        "stages": {
            "xgboost_validation_features": {
                "cmd": f"{python} runner.py validation",
                "deps": ["runner.py"],
                "outs": ["validation.json"],
            },
            "xgboost_benchmark_train": {
                "cmd": f"{python} runner.py train",
                "deps": ["runner.py", "validation.json", "benchmark.cfg"],
                "outs": ["model.json", "training_record.json"],
            },
            "xgboost_benchmark_evaluate": {
                "cmd": f"{python} runner.py evaluate",
                "deps": [
                    "runner.py",
                    "validation.json",
                    "model.json",
                    "training_record.json",
                ],
                "outs": ["manifest.json"],
                "metrics": [{"metrics.json": {"cache": False}}],
            },
        }
    }
    (tmp_path / "dvc.yaml").write_text(yaml.safe_dump(fixture, sort_keys=False))
    _run(tmp_path, "repro")
    first = {
        name: _hash(tmp_path / name)
        for name in (
            "validation.json",
            "model.json",
            "training_record.json",
            "metrics.json",
            "manifest.json",
        )
    }
    assert (tmp_path / "events.log").read_text().splitlines() == [
        "validation",
        "train",
        "evaluate",
    ]
    (tmp_path / "events.log").write_text("")
    assert "didn't change" in _run(tmp_path, "repro")
    assert not (tmp_path / "events.log").read_text()
    _run(tmp_path, "repro", "--force")
    assert first == {name: _hash(tmp_path / name) for name in first}
    (tmp_path / "events.log").write_text("")
    (tmp_path / "benchmark.cfg").write_text("rounds=9\n")
    _run(tmp_path, "repro")
    assert (tmp_path / "events.log").read_text().splitlines() == [
        "train",
        "evaluate",
    ]
