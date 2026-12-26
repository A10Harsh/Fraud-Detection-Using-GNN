"""Synthetic HGNN objectives, causal validation, optimization and recovery."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from fraud_detection.features.assembly import AssembledFeatures
from fraud_detection.graph.architecture import load_graph_architecture
from fraud_detection.graph.nodes import EntityVocabulary
from fraud_detection.graph.sampling import SamplingProfile, TemporalNeighborSampler
from fraud_detection.graph.temporal import TemporalGraphIndex
from fraud_detection.graph.temporal_replay import TemporalValidationReplay
from fraud_detection.models.hgnn import HGNN, HGNNContractError, load_hgnn_config
from fraud_detection.models.hgnn_objective import (
    positive_class_weight,
    seed_loss,
    select_training_seeds,
)
from fraud_detection.models.hgnn_training import (
    fit_hgnn,
    load_checkpoint,
    select_device,
    train_one_epoch,
)
from fraud_detection.models.hgnn_training_config import (
    load_training_config,
    validate_training_config,
)
from fraud_detection.models.hgnn_validation_data import (
    ValidationInputs,
    prepare_validation_inputs,
)
from fraud_detection.models.minibatch import build_training_batch

ROOT = Path(__file__).resolve().parents[1]
ARCHITECTURE = load_graph_architecture(ROOT)
TRAIN_HASH = "a" * 64


def _fixture(
    width: int = 6,
) -> tuple[
    TemporalNeighborSampler,
    torch.Tensor,
    torch.Tensor,
    ValidationInputs,
    dict[str, int],
]:
    counts = {
        entity.node_type: (1 if entity.node_type == "card1" else 0)
        for entity in ARCHITECTURE.entities
    }
    edges = {name: np.empty((2, 0), dtype=np.int64) for name in counts}
    edges["card1"] = np.array([[0, 1, 2, 3, 4, 5], [0] * 6], dtype=np.int64)
    vocabularies = {
        entity.node_type: EntityVocabulary(
            entity, {"i:1": 0} if entity.node_type == "card1" else {}
        )
        for entity in ARCHITECTURE.entities
    }
    index = TemporalGraphIndex(
        np.array([1, 2, 3, 4, 5, 6], dtype=np.int64),
        edges,
        counts,
        vocabularies,
    )
    sampler = TemporalNeighborSampler(
        index, SamplingProfile("fanout_5", {name: 2 for name in counts}, 42)
    )
    features = torch.arange(6 * width, dtype=torch.float32).reshape(6, width) / 10
    labels = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long)
    replay = TemporalValidationReplay(index)
    source = {
        entity.source_column: (1 if entity.node_type == "card1" else None)
        for entity in ARCHITECTURE.entities
    }
    seeds = (
        replay.make_seed(6, 1006, 7, source),
        replay.make_seed(7, 1007, 7, source),
        replay.make_seed(8, 1008, 8, source),
        replay.make_seed(9, 1009, 9, source),
    )
    validation = ValidationInputs(
        torch.cat((features, torch.zeros((4, width)))),
        torch.tensor([0, 1, 0, 1], dtype=torch.long),
        (seeds[:2], (seeds[2],), (seeds[3],)),
        6,
        tuple(f"f{i}" for i in range(width)),
        TRAIN_HASH,
    )
    return sampler, features, labels, validation, counts


def test_loss_formulas_training_only_weight_and_sampling_controls() -> None:
    logits = torch.zeros(2, requires_grad=True)
    labels = torch.tensor([0, 1], dtype=torch.long)
    assert seed_loss(logits, labels, objective="bce").item() == pytest.approx(np.log(2))
    expected_weighted = np.log(2) * (1 + 3) / 2
    assert seed_loss(
        logits, labels, objective="weighted_bce", positive_weight=3
    ).item() == pytest.approx(expected_weighted)
    focal = seed_loss(
        logits, labels, objective="focal", focal_alpha=0.25, focal_gamma=2
    )
    assert focal.item() == pytest.approx(np.log(2) * 0.25 * 0.5)
    focal.backward()
    assert torch.isfinite(logits.grad).all()
    training = torch.tensor([0, 0, 0, 1], dtype=torch.long)
    assert positive_class_weight(training) == 3
    candidates = [0, 1, 2, 3]
    natural = select_training_seeds(
        training, candidates, strategy="natural", random_seed=7
    )
    balanced = select_training_seeds(
        training, candidates, strategy="balanced", random_seed=7
    )
    assert set(natural) == set(candidates)
    assert len(balanced) == 2 and sum(training[balanced]).item() == 1
    assert balanced == select_training_seeds(
        training, candidates, strategy="balanced", random_seed=7
    )
    with pytest.raises(HGNNContractError, match="finite logits"):
        seed_loss(torch.tensor([float("nan")]), labels[:1], objective="bce")


def test_training_config_and_device_reject_unsafe_combinations() -> None:
    config = load_training_config(ROOT)
    raw = {"version": 1, "status": "experimental_unselected", **vars(config)}
    raw["seed_strategy"], raw["loss"] = "balanced", "weighted_bce"
    with pytest.raises(HGNNContractError, match="combined"):
        validate_training_config(raw)
    assert select_device("cpu").type == "cpu"
    with pytest.raises(HGNNContractError, match="Device"):
        select_device("mps")


def test_training_mode_seed_isolation_with_controlled_dropout_randomness() -> None:
    sampler, features, labels, _, counts = _fixture()
    batch = build_training_batch(
        sampler, [3, 5], features, labels, ARCHITECTURE, batch_size=2
    )
    changed = features.clone()
    changed[5] = 999
    mutated = build_training_batch(
        sampler, [3, 5], changed, labels, ARCHITECTURE, batch_size=2
    )
    torch.manual_seed(10)
    model = HGNN(ARCHITECTURE, counts, 6, load_hgnn_config(ROOT)).train()
    torch.manual_seed(123)
    first = model(batch.graph, batch.seed_indices).logits[0]
    torch.manual_seed(123)
    second = model(mutated.graph, mutated.seed_indices).logits[0]
    assert first.item() == pytest.approx(second.item(), abs=1e-6, rel=1e-5)


def test_nonfinite_gradient_blocks_parameter_update() -> None:
    sampler, features, labels, _, counts = _fixture()
    config = replace(load_training_config(ROOT), batch_size=2)
    model = HGNN(ARCHITECTURE, counts, 6, load_hgnn_config(ROOT))
    before = model.classifier.weight.detach().clone()
    hook = model.classifier.weight.register_hook(
        lambda gradient: gradient * float("nan")
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    with pytest.raises(HGNNContractError, match="gradient"):
        train_one_epoch(
            model,
            sampler,
            ARCHITECTURE,
            features,
            labels,
            [0, 1],
            config,
            optimizer,
            torch.device("cpu"),
            None,
        )
    hook.remove()
    assert torch.equal(before, model.classifier.weight)


@pytest.mark.parametrize("width", [6, 10])
def test_training_validation_checkpoint_and_resume(width: int, tmp_path: Path) -> None:
    sampler, features, labels, validation, counts = _fixture(width)
    config = replace(
        load_training_config(ROOT),
        feature_variant="initial" if width == 6 else "expanded",
        batch_size=2,
        epochs=1,
        early_stopping_patience=2,
    )
    torch.manual_seed(7)
    model = HGNN(ARCHITECTURE, counts, width, load_hgnn_config(ROOT))
    before = model.transaction_projection.weight.detach().clone()
    result = fit_hgnn(
        model,
        sampler,
        ARCHITECTURE,
        features,
        labels,
        list(range(6)),
        validation,
        config,
        tmp_path,
        fingerprint=TRAIN_HASH + ":synthetic",
    )
    assert result.best_epoch == 1 and result.best_checkpoint.exists()
    assert len(result.history) == 1
    assert not torch.equal(before, model.transaction_projection.weight)
    assert result.history[0]["validation"]["rows"] == 4
    assert result.history[0]["validation"]["fraud_prevalence"] == 0.5
    saved = torch.load(result.best_checkpoint, weights_only=True)
    fresh = HGNN(ARCHITECTURE, counts, width, load_hgnn_config(ROOT))
    fresh_optimizer = torch.optim.AdamW(fresh.parameters(), lr=config.learning_rate)
    fresh_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        fresh_optimizer, mode="max"
    )
    load_checkpoint(
        result.best_checkpoint,
        fresh,
        fresh_optimizer,
        fresh_scheduler,
        fingerprint=saved["fingerprint"],
        device=torch.device("cpu"),
    )
    comparison = build_training_batch(
        sampler, [3], features, labels, ARCHITECTURE, batch_size=1
    )
    fresh.eval()
    model.eval()
    with torch.inference_mode():
        assert torch.equal(
            model(comparison.graph, comparison.seed_indices).logits,
            fresh(comparison.graph, comparison.seed_indices).logits,
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max")
    with pytest.raises(HGNNContractError, match="fingerprint"):
        load_checkpoint(
            result.latest_checkpoint,
            model,
            optimizer,
            scheduler,
            fingerprint="wrong",
            device=torch.device("cpu"),
        )
    resumed = fit_hgnn(
        model,
        sampler,
        ARCHITECTURE,
        features,
        labels,
        list(range(6)),
        validation,
        replace(config, epochs=2),
        tmp_path,
        fingerprint=TRAIN_HASH + ":synthetic",
        resume=True,
    )
    assert len(resumed.history) == 2
    assert resumed.best_validation_ap == max(
        record["validation"]["average_precision"] for record in resumed.history
    )


def test_validation_provenance_rejects_id_or_fit_mismatch() -> None:
    sampler, features, _, validation, _ = _fixture()
    names = tuple(f"f{i}" for i in range(6))
    assembled = AssembledFeatures(
        pl.Series("TransactionID", [1006, 1007, 1008, 1009]),
        pl.DataFrame({name: [0.0] * 4 for name in names}),
        ("q",) * 6,
        pl.DataFrame(),
    )
    bundle = SimpleNamespace(
        manifest={
            "training_sha256": TRAIN_HASH,
            "features": {"initial": {"names": names}},
        },
        temporal_index=sampler.index,
        views={"initial": {"txn": SimpleNamespace(x=features)}},
    )
    numerical = SimpleNamespace(
        model="hgnn",
        manifest={"training_sha256": TRAIN_HASH, "contract_sha256": TRAIN_HASH},
    )
    categorical = SimpleNamespace(
        manifest={"training_sha256": TRAIN_HASH, "contract_sha256": TRAIN_HASH}
    )
    prepared = prepare_validation_inputs(
        bundle,
        "initial",
        assembled,
        numerical,
        categorical,
        validation.tied_batches,
        validation.labels,
    )
    assert prepared.feature_rows.shape == (10, 6)
    broken = replace(
        assembled, transaction_ids=pl.Series("TransactionID", [1007, 1006, 1008, 1009])
    )
    with pytest.raises(HGNNContractError, match="alignment"):
        prepare_validation_inputs(
            bundle,
            "initial",
            broken,
            numerical,
            categorical,
            validation.tied_batches,
            validation.labels,
        )
    numerical.manifest["training_sha256"] = "b" * 64
    with pytest.raises(HGNNContractError, match="provenance"):
        prepare_validation_inputs(
            bundle,
            "initial",
            assembled,
            numerical,
            categorical,
            validation.tied_batches,
            validation.labels,
        )
