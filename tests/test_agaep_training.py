"""Phase 8D objective, alternating updates and checkpoint provenance."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from fraud_detection.models.agaep_checkpoint import (
    load_adversarial_checkpoint,
    load_supervised_discriminator,
    save_adversarial_checkpoint,
)
from fraud_detection.models.agaep_contract import AGAEPContractError
from fraud_detection.models.agaep_fit import fit_agaep
from fraud_detection.models.agaep_generator import (
    EdgeTypeAttentionGenerator,
    GeneratorCandidates,
)
from fraud_detection.models.agaep_training import alternating_step, budget_penalty
from fraud_detection.models.agaep_training_config import (
    AGAEPTrainingConfig,
    load_agaep_training_config,
    validate_agaep_training_config,
)
from fraud_detection.models.hgnn import HGNN
from fraud_detection.models.hgnn_checkpoint import save_checkpoint
from fraud_detection.models.hgnn_objective import seed_loss
from fraud_detection.models.minibatch import SeedBatch, _assemble_batch
from test_agaep_generator import ARCH, ROOT, _fixture
from test_hgnn_training import TRAIN_HASH
from test_hgnn_training import _fixture as _replay_fixture


def _training_fixture(
    width: int = 6, *, isolated: bool = False
) -> tuple[
    SeedBatch,
    GeneratorCandidates,
    HGNN,
    EdgeTypeAttentionGenerator,
    dict[str, int],
    AGAEPTrainingConfig,
    torch.optim.Optimizer,
    torch.optim.Optimizer,
]:
    graph, samples, candidates, discriminator, generator, counts = _fixture(
        width, isolated=isolated
    )
    features = torch.arange(5 * width, dtype=torch.float32).reshape(5, width) / 10
    labels = torch.tensor([0, 1, 0, 1, 0], dtype=torch.long)
    batch = _assemble_batch(samples, features, ARCH, labels)
    config = load_agaep_training_config(ROOT)
    if width == 10:
        config = replace(config, feature_variant="expanded")
    d_opt = torch.optim.AdamW(discriminator.parameters(), lr=0.001)
    g_opt = torch.optim.AdamW(generator.parameters(), lr=0.001)
    assert graph.num_graphs == batch.graph.num_graphs
    return batch, candidates, discriminator, generator, counts, config, d_opt, g_opt


def test_config_rejects_balanced_weighted_and_invalid_budget() -> None:
    config = load_agaep_training_config(ROOT)
    assert config.seed_strategy == "natural" and config.loss == "bce"
    raw = {"version": 1, "status": "experimental_unselected", **asdict(config)}
    for changed in (
        {"seed_strategy": "balanced"},
        {"loss": "weighted_bce"},
        {"max_removed_fraction": 1.1},
        {"generator_steps_per_batch": 0},
    ):
        with pytest.raises(AGAEPContractError):
            validate_agaep_training_config(raw | changed)
    assert replace(config, loss="focal").loss == "focal"


def test_generator_objective_sign_and_expected_budget_gradient() -> None:
    # Descent on -BCE increases the perturbed classification loss locally.
    logit = torch.tensor([0.3], requires_grad=True)
    labels = torch.tensor([1])
    loss = seed_loss(
        logit,
        labels,
        objective="bce",
        positive_weight=None,
        focal_alpha=0.25,
        focal_gamma=2.0,
    )
    expected = torch.autograd.grad(loss, logit, retain_graph=True)[0]
    adversarial = torch.autograd.grad(-loss, logit)[0]
    assert torch.equal(adversarial, -expected)

    batch, candidates, discriminator, generator, _, _, _, _ = _training_fixture()
    states = discriminator(
        batch.graph, candidates.seed_indices
    ).transaction_embeddings.detach()
    from fraud_detection.models.agaep_generator import hgnn_entity_states

    scores = generator(
        batch.graph,
        candidates,
        states,
        {
            key: value.detach()
            for key, value in hgnn_entity_states(discriminator, batch.graph).items()
        },
    )
    penalty = budget_penalty(scores, candidates, 0.0)
    assert penalty >= 0
    penalty.backward()
    assert generator.edge_network[0].weight.grad is not None
    assert torch.isfinite(generator.edge_network[0].weight.grad).all()


@pytest.mark.parametrize("width", [6, 10])
@pytest.mark.parametrize("loss", ["bce", "focal"])
def test_alternating_step_updates_both_networks_without_gradient_leakage(
    width: int, loss: str
) -> None:
    batch, _, discriminator, generator, counts, config, d_opt, g_opt = (
        _training_fixture(width)
    )
    config = replace(config, loss=loss, max_removed_fraction=0.5)
    before_d = discriminator.classifier.weight.detach().clone()
    before_g = generator.edge_network[0].weight.detach().clone()
    measured = alternating_step(
        discriminator,
        generator,
        batch,
        ARCH,
        counts,
        config,
        d_opt,
        g_opt,
        random_seed=3,
        device=torch.device("cpu"),
    )
    assert measured.candidate_edges == 12
    assert 0 <= measured.removed_edges <= 6
    assert 0 <= measured.perturbation_rate <= 0.5
    assert all(
        torch.isfinite(torch.tensor(value)) for value in asdict(measured).values()
    )
    assert measured.generator_gradient_norm > 0
    assert measured.discriminator_gradient_norm > 0
    assert not torch.equal(discriminator.classifier.weight, before_d)
    assert not torch.equal(generator.edge_network[0].weight, before_g)
    # D update occurs after G gradients are cleared and G parameters are frozen.
    assert all(parameter.grad is None for parameter in generator.parameters())
    assert all(parameter.requires_grad for parameter in discriminator.parameters())
    assert all(parameter.requires_grad for parameter in generator.parameters())
    assert d_opt.state and g_opt.state


def test_isolated_batch_has_finite_discriminator_update() -> None:
    batch, _, discriminator, generator, counts, config, d_opt, g_opt = (
        _training_fixture(isolated=True)
    )
    measured = alternating_step(
        discriminator,
        generator,
        batch,
        ARCH,
        counts,
        config,
        d_opt,
        g_opt,
        random_seed=3,
        device=torch.device("cpu"),
    )
    assert measured.candidate_edges == measured.removed_edges == 0
    assert measured.generator_gradient_norm == 0
    assert measured.discriminator_gradient_norm > 0


def test_zero_budget_does_not_decay_generator_parameters() -> None:
    batch, _, discriminator, generator, counts, config, d_opt, g_opt = (
        _training_fixture()
    )
    config = replace(config, max_removed_fraction=0.0, budget_penalty_weight=0.0)
    before = generator.edge_network[0].weight.detach().clone()
    measured = alternating_step(
        discriminator,
        generator,
        batch,
        ARCH,
        counts,
        config,
        d_opt,
        g_opt,
        random_seed=3,
        device=torch.device("cpu"),
    )
    assert measured.removed_edges == 0
    assert measured.generator_gradient_norm == 0
    assert torch.equal(generator.edge_network[0].weight, before)
    assert not g_opt.state


def test_future_transaction_and_label_cannot_change_earlier_training_step() -> None:
    outcomes = []
    weights = []
    for future_feature, future_label in ((9.0, 0), (1000.0, 1)):
        _, samples, _, discriminator, generator, counts = _fixture(
            future=future_feature
        )
        features = torch.arange(30, dtype=torch.float32).reshape(5, 6) / 10
        features[-1] = future_feature
        labels = torch.tensor([0, 1, 0, 1, future_label], dtype=torch.long)
        batch = _assemble_batch(samples[:1], features, ARCH, labels)
        config = replace(load_agaep_training_config(ROOT), max_removed_fraction=0.5)
        d_opt = torch.optim.AdamW(discriminator.parameters(), lr=0.001)
        g_opt = torch.optim.AdamW(generator.parameters(), lr=0.001)
        torch.manual_seed(101)
        outcomes.append(
            alternating_step(
                discriminator,
                generator,
                batch,
                ARCH,
                counts,
                config,
                d_opt,
                g_opt,
                random_seed=17,
                device=torch.device("cpu"),
            )
        )
        weights.append(discriminator.classifier.weight.detach().clone())
    assert outcomes[0] == outcomes[1]
    assert torch.equal(weights[0], weights[1])


def test_supervised_initialization_and_adversarial_resume(tmp_path: Path) -> None:
    _, _, discriminator, generator, _, _, d_opt, g_opt = _training_fixture()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(d_opt)
    baseline = tmp_path / "supervised.pt"
    save_checkpoint(
        baseline,
        discriminator,
        d_opt,
        scheduler,
        epoch=1,
        best_epoch=1,
        best_ap=0.2,
        stale_epochs=0,
        history=[],
        fingerprint="e1-provenance",
    )
    original = discriminator.classifier.weight.detach().clone()
    with torch.no_grad():
        discriminator.classifier.weight.add_(1)
    with pytest.raises(AGAEPContractError, match="fingerprint"):
        load_supervised_discriminator(
            baseline, discriminator, fingerprint="wrong", device=torch.device("cpu")
        )
    load_supervised_discriminator(
        baseline, discriminator, fingerprint="e1-provenance", device=torch.device("cpu")
    )
    assert torch.equal(discriminator.classifier.weight, original)
    path = tmp_path / "adversarial.pt"
    save_adversarial_checkpoint(
        path,
        discriminator,
        generator,
        d_opt,
        g_opt,
        epoch=2,
        best_epoch=2,
        best_ap=0.3,
        history=[{"epoch": 1}, {"epoch": 2}],
        fingerprint="e3-provenance",
    )
    with torch.no_grad():
        generator.null_context.add_(1)
    with pytest.raises(AGAEPContractError, match="fingerprint"):
        load_adversarial_checkpoint(
            path,
            discriminator,
            generator,
            d_opt,
            g_opt,
            fingerprint="wrong",
            device=torch.device("cpu"),
        )
    state = load_adversarial_checkpoint(
        path,
        discriminator,
        generator,
        d_opt,
        g_opt,
        fingerprint="e3-provenance",
        device=torch.device("cpu"),
    )
    assert state["epoch"] == 2 and state["best_ap"] == 0.3
    assert torch.equal(generator.null_context, torch.zeros_like(generator.null_context))


def test_bounded_fit_reuses_chronological_validation_and_preserves_e1(
    tmp_path: Path,
) -> None:
    sampler, features, labels, validation, counts = _replay_fixture()
    from fraud_detection.models.agaep_contract import load_agaep_config
    from fraud_detection.models.hgnn import load_hgnn_config

    discriminator = HGNN(ARCH, counts, 6, load_hgnn_config(ROOT))
    generator = EdgeTypeAttentionGenerator(ARCH, load_agaep_config(ROOT))
    optimizer = torch.optim.AdamW(discriminator.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
    baseline = tmp_path / "e1.pt"
    save_checkpoint(
        baseline,
        discriminator,
        optimizer,
        scheduler,
        epoch=1,
        best_epoch=1,
        best_ap=0.2,
        stale_epochs=0,
        history=[],
        fingerprint="verified-e1",
    )
    baseline_bytes = baseline.read_bytes()
    config = replace(
        load_agaep_training_config(ROOT), epochs=1, max_removed_fraction=0.5
    )
    result = fit_agaep(
        discriminator,
        generator,
        sampler,
        ARCH,
        counts,
        features,
        labels,
        [3, 4],
        validation,
        config,
        tmp_path / "e3",
        fingerprint=f"synthetic:{TRAIN_HASH}",
        supervised_checkpoint=baseline,
        supervised_fingerprint="verified-e1",
    )
    assert result["best_epoch"] == 1
    assert 0 <= result["best_validation_ap"] <= 1
    assert len(result["history"]) == 1
    assert result["history"][0]["validation"]["rows"] == 4
    assert result["history"][0]["train"]["candidate_edges"] > 0
    assert baseline.read_bytes() == baseline_bytes
    assert result["best_checkpoint"].is_file()
