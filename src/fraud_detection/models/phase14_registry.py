"""Local MLflow registration and explicit-version loading for experimental E4."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

from fraud_detection.models.phase9a_standalone import sha256
from fraud_detection.models.phase14_bundle import load_bundle
from fraud_detection.models.phase14_inference import E4InferenceEngine

MODEL_NAME = "E4_Experimental_Candidate"


def register(bundle: Path, tracking_db: Path, root: Path) -> dict:
    """Log verified bundle and evidence; never assign a production stage or alias."""
    _, _, config, _, _ = load_bundle(bundle)
    bundle_hash = sha256(bundle.read_bytes())
    mlflow.set_tracking_uri(f"sqlite:///{tracking_db.resolve()}")
    mlflow.set_experiment("phase14_frozen_e4_inference")
    client = MlflowClient()
    heldout_experiment = client.get_experiment_by_name("phase9bc_manual_heldout")
    config_hash = sha256(
        (root / "models/phase9bc/evaluation/e4_frozen_inference.json").read_bytes()
    )
    heldout_runs = (
        client.search_runs(
            [heldout_experiment.experiment_id],
            filter_string=f"params.frozen_config_sha256 = '{config_hash}'",
        )
        if heldout_experiment
        else []
    )
    heldout_run_id = heldout_runs[0].info.run_id if len(heldout_runs) == 1 else None
    existing = client.search_registered_models(filter_string=f"name='{MODEL_NAME}'")
    if existing:
        for version in client.search_model_versions(f"name='{MODEL_NAME}'"):
            if version.tags.get("bundle_sha256") == bundle_hash:
                if heldout_run_id:
                    client.set_model_version_tag(
                        MODEL_NAME,
                        version.version,
                        "phase9d_heldout_run_id",
                        heldout_run_id,
                    )
                return {
                    "name": MODEL_NAME,
                    "version": version.version,
                    "run_id": version.run_id,
                    "bundle_sha256": bundle_hash,
                }
    evidence = json.loads(
        (root / "models/phase9a/full_validation/evidence.json").read_text()
    )
    selected = json.loads(
        (root / "models/phase9bc/evaluation/mlflow_runs.json").read_text()
    )
    heldout = json.loads(
        (root / "models/phase9d/heldout/evaluation/metrics.json").read_text()
    )
    if heldout["frozen_config_sha256"] != sha256(
        (root / "models/phase9bc/evaluation/e4_frozen_inference.json").read_bytes()
    ):
        raise ValueError("Held-out evidence does not match frozen E4 candidate")
    with mlflow.start_run(run_name="E4_experimental_bundle") as run:
        mlflow.set_tags(
            {
                "status": "experimental_candidate_only",
                "promotion_approved": "false",
                "bundle_sha256": bundle_hash,
                "phase9a_validation_run_id": evidence["local_mlflow_runs"]["E4"],
                "phase9bc_selection_run_id": selected["E4"],
                "heldout_evidence_sha256": sha256(
                    (
                        root / "models/phase9d/heldout/evaluation/metrics.json"
                    ).read_bytes()
                ),
                "limitation": "held-out operating constraints breached; 15 risks open",
                **(
                    {"phase9d_heldout_run_id": heldout_run_id} if heldout_run_id else {}
                ),
            }
        )
        mlflow.log_params(
            {
                "model": "E4",
                "architecture": config["inference"]["architecture"],
                "fanout": config["inference"]["fanout"],
                "threshold": config["threshold"],
                "calibrator": config["calibrator"]["method"],
                "checkpoint_sha256": config["model_reference"]["checkpoint_sha256"],
            }
        )
        mlflow.log_metrics(
            {
                "heldout_average_precision": heldout["metrics"]["average_precision"],
                "heldout_roc_auc": heldout["metrics"]["roc_auc"],
                "heldout_fpr": heldout["metrics"]["false_positive_rate"],
                "heldout_brier": heldout["metrics"]["brier"],
            }
        )
        mlflow.log_artifact(str(bundle))
        mlflow.log_artifact(
            str(root / "models/phase9d/heldout/evaluation/metrics.json")
        )
        run_id = run.info.run_id
    if not existing:
        client.create_registered_model(
            MODEL_NAME, tags={"status": "experimental_candidate_only"}
        )
    source = f"runs:/{run_id}/{bundle.name}"
    version = client.create_model_version(
        MODEL_NAME,
        source,
        run_id,
        tags={
            "status": "experimental_candidate_only",
            "bundle_sha256": bundle_hash,
            **({"phase9d_heldout_run_id": heldout_run_id} if heldout_run_id else {}),
        },
    )
    return {
        "name": MODEL_NAME,
        "version": version.version,
        "run_id": run_id,
        "bundle_sha256": bundle_hash,
    }


def load_version(tracking_db: Path, version: int) -> E4InferenceEngine:
    """Load an explicit registry version; passing an older version rolls back."""
    if version < 1:
        raise ValueError("An explicit positive model version is required")
    mlflow.set_tracking_uri(f"sqlite:///{tracking_db.resolve()}")
    record = MlflowClient().get_model_version(MODEL_NAME, str(version))
    if record.tags.get("status") != "experimental_candidate_only":
        raise ValueError("Only experimental candidate versions are supported")
    path = Path(mlflow.artifacts.download_artifacts(artifact_uri=record.source))
    if sha256(path.read_bytes()) != record.tags["bundle_sha256"]:
        raise ValueError("Registered E4 bundle checksum changed")
    return E4InferenceEngine(path, model_version=f"{MODEL_NAME}/{version}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Register frozen experimental E4")
    parser.add_argument(
        "--bundle", type=Path, default=Path("artifacts/phase14/e4_inference_bundle.zip")
    )
    parser.add_argument(
        "--tracking-db",
        type=Path,
        default=Path("models/phase9a/full_validation/mlflow.db"),
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    print(register(args.bundle, args.tracking_db, args.root))


if __name__ == "__main__":
    main()
