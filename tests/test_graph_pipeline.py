"""Phase 6F graph lineage and deterministic-output configuration checks."""

from __future__ import annotations

from pathlib import Path

import yaml


def test_graph_stages_have_precise_lineage_and_no_test_data() -> None:
    root = Path(__file__).resolve().parents[1]
    stages = yaml.safe_load((root / "dvc.yaml").read_text())["stages"]
    graph_names = (
        "graph_nodes",
        "graph_edges",
        "graph_analytics",
        "graph_temporal",
        "graph_portable",
    )
    for name in graph_names:
        stage = stages[name]
        dependencies = set(stage["deps"])
        assert "src/fraud_detection/graph" not in dependencies
        assert not any(
            "data/raw" in item or "data/splits/test" in item for item in dependencies
        )
        assert not any("run.json" in item for item in stage["outs"])
    node_dependencies = set(stages["graph_nodes"]["deps"])
    assert "src/fraud_detection/graph/temporal.py" not in node_dependencies
    assert "src/fraud_detection/graph/serialization.py" not in node_dependencies
    assert (
        "artifacts/feature_engineering/model_features/xgboost_baseline.parquet"
        not in node_dependencies
    )
    assert "data/splits/validation.parquet" in stages["graph_temporal"]["deps"]
    assert "data/splits/validation.parquet" not in stages["graph_analytics"]["deps"]
    assert stages["graph_temporal"]["outs"] == ["artifacts/graph/temporal/summary.json"]


def test_graph_stages_are_locked_after_reproduction() -> None:
    root = Path(__file__).resolve().parents[1]
    stages = yaml.safe_load((root / "dvc.lock").read_text())["stages"]
    for name in (
        "graph_nodes",
        "graph_edges",
        "graph_analytics",
        "graph_temporal",
        "graph_portable",
    ):
        assert stages[name]["outs"]
