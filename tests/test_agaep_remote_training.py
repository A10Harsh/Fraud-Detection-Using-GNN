"""Remote AGAEP limits, baseline reuse and transfer provenance guards."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import mlflow
import pytest
import torch

from fraud_detection.models.agaep_benchmark import benchmark_agaep_steps
from fraud_detection.models.agaep_contract import AGAEPContractError
from fraud_detection.models.agaep_remote_training import (
    _baseline_provenance,
    require_remote_limits,
    run_remote_agaep,
)
from fraud_detection.models.agaep_training_config import load_agaep_training_config
from fraud_detection.models.hgnn_experiment_transfer import (
    export_experiment,
    import_to_mlflow,
)

ROOT = Path(__file__).resolve().parents[1]


def test_full_training_requires_explicit_opt_in() -> None:
    for training, validation in ((None, None), (32, None), (None, 128), (1, 128)):
        with pytest.raises(AGAEPContractError):
            require_remote_limits(training, validation, allow_full_training=False)
    require_remote_limits(32, 128, allow_full_training=False)
    require_remote_limits(None, None, allow_full_training=True)


def test_benchmark_rejects_out_of_scope_settings_without_data(tmp_path: Path) -> None:
    with pytest.raises(AGAEPContractError, match="benchmark"):
        benchmark_agaep_steps(
            tmp_path,
            feature_variant="initial",
            device_name="cpu",
            batch_sizes=(512,),
        )


def test_e1_checkpoint_must_match_bundle_and_sampling(tmp_path: Path) -> None:
    baseline = tmp_path / "E1"
    baseline.mkdir()
    torch.save(
        {"schema_version": 1, "fingerprint": "verified-e1", "best_epoch": 2},
        baseline / "best.pt",
    )
    provenance = {
        "bundle_manifest_sha256": "a" * 64,
        "config": {
            "feature_variant": "initial",
            "fanout_profile": "fanout_5",
            "hops": 2,
            "seed_strategy": "natural",
        },
        "bounded_training_seeds": 32,
        "bounded_validation_rows": 128,
        "mlflow_run_id": "e1-run",
    }
    (baseline / "provenance.json").write_text(json.dumps(provenance))
    config = load_agaep_training_config(ROOT)
    path, fingerprint, observed = _baseline_provenance(
        baseline, "a" * 64, config, 32, 128
    )
    assert path.name == "best.pt"
    assert fingerprint == "verified-e1"
    assert observed["mlflow_run_id"] == "e1-run"
    for changed in (
        ("b" * 64, config, 32, 128),
        ("a" * 64, replace(config, feature_variant="expanded"), 32, 128),
        ("a" * 64, config, 64, 128),
    ):
        with pytest.raises(AGAEPContractError, match="provenance"):
            _baseline_provenance(baseline, *changed)


def test_e4_rejects_bce_before_bundle_or_training(tmp_path: Path) -> None:
    with pytest.raises(AGAEPContractError, match="E4 requires Focal"):
        run_remote_agaep(
            tmp_path,
            tmp_path / "output",
            load_agaep_training_config(ROOT),
            experiment="E4",
            e1_directory=tmp_path / "E1",
            max_training_seeds=32,
            max_validation_rows=128,
        )


def test_e3_cannot_overwrite_preserved_e1_or_existing_run(tmp_path: Path) -> None:
    config = load_agaep_training_config(ROOT)
    e1 = tmp_path / "E1"
    with pytest.raises(AGAEPContractError, match="separate"):
        run_remote_agaep(
            tmp_path,
            e1,
            config,
            experiment="E3",
            e1_directory=e1,
            max_training_seeds=32,
            max_validation_rows=128,
        )
    output = tmp_path / "E3"
    output.mkdir()
    (output / "best.pt").write_bytes(b"existing")
    with pytest.raises(AGAEPContractError, match="resume"):
        run_remote_agaep(
            tmp_path,
            output,
            config,
            experiment="E3",
            e1_directory=e1,
            max_training_seeds=32,
            max_validation_rows=128,
        )


def test_agaep_export_import_keeps_baseline_identity(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    for name in ("best.pt", "latest.pt"):
        (run / name).write_bytes(name.encode())
    baseline_hash = "e" * 64
    (run / "history.json").write_text(
        json.dumps(
            [
                {
                    "epoch": 1,
                    "train": {"generator_loss": -0.5, "perturbation_rate": 0.2},
                    "validation": {"average_precision": 0.25},
                }
            ]
        )
    )
    (run / "summary.json").write_text(
        json.dumps(
            {
                "experiment": "E3",
                "baseline_best_sha256": baseline_hash,
                "mlflow_run_id": "e3-run",
                "best_epoch": 1,
                "best_validation_ap": 0.25,
                "training_seeds": 32,
                "validation_rows": 128,
                "runtime_seconds": 1.0,
                "peak_rss_bytes": 1024,
            }
        )
    )
    (run / "provenance.json").write_text(
        json.dumps(
            {
                "experiment": "E3",
                "baseline_best_sha256": baseline_hash,
                "baseline_mlflow_run_id": "e1-run",
                "mlflow_run_id": "e3-run",
                "bundle_manifest_sha256": "a" * 64,
                "git_commit": "b" * 40,
                "training_sha256": "c" * 64,
                "validation_sha256": "d" * 64,
                "config": {"feature_variant": "initial", "loss": "bce"},
            }
        )
    )
    archive = tmp_path / "export.zip"
    export_experiment(run, archive)
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    original = mlflow.get_tracking_uri()
    try:
        import_to_mlflow(archive, tmp_path / "imported", tracking_uri)
        client = mlflow.tracking.MlflowClient(tracking_uri)
        experiment = client.get_experiment_by_name("phase8_agaep_imports")
        assert experiment is not None
        runs = client.search_runs([experiment.experiment_id])
        assert len(runs) == 1
        assert runs[0].data.tags["baseline_best_sha256"] == baseline_hash
        assert runs[0].data.tags["baseline_mlflow_run_id"] == "e1-run"
        assert runs[0].data.metrics["train_generator_loss"] == -0.5
        assert runs[0].data.metrics["validation_average_precision"] == 0.25
    finally:
        mlflow.set_tracking_uri(original)
