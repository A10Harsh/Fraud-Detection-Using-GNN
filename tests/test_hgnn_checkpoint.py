"""CPU-executable regression checks for portable CUDA RNG restoration."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from fraud_detection.models.hgnn import HGNNContractError
from fraud_detection.models.hgnn_checkpoint import load_checkpoint, save_checkpoint


def _states() -> tuple[torch.nn.Module, torch.optim.Optimizer, object]:
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
    return model, optimizer, scheduler


def test_cuda_rng_restore_preserves_cpu_bytes_and_device_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulate map_location moving CUDA RNG tensors without requiring a GPU."""
    path = tmp_path / "checkpoint.pt"
    original_rng = torch.get_rng_state().clone()
    cuda_states = (
        torch.tensor([0, 1, 255], dtype=torch.uint8),
        torch.tensor([17, 18, 19, 20], dtype=torch.uint8),
    )
    model, optimizer, scheduler = _states()
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "is_available", lambda: True)
        patch.setattr(
            torch.cuda,
            "get_rng_state_all",
            lambda: [rng.clone() for rng in cuda_states],
        )
        save_checkpoint(
            path,
            model,
            optimizer,
            scheduler,
            epoch=1,
            best_epoch=1,
            best_ap=0.25,
            stale_epochs=0,
            history=[],
            fingerprint="verified-bundle-and-config",
        )
    recorded = torch.load(path, map_location="cpu", weights_only=True)
    assert recorded["schema_version"] == 1
    assert recorded["fingerprint"] == "verified-bundle-and-config"
    assert [bytes(rng.tolist()) for rng in recorded["cuda_rng"]] == [
        bytes(rng.tolist()) for rng in cuda_states
    ]

    class MappedCudaRng:
        def __init__(self, value: torch.Tensor) -> None:
            self.value = value
            self.device = torch.device("cuda")

        def cpu(self) -> torch.Tensor:
            return self.value.clone()

    mapped = dict(recorded)
    mapped["cuda_rng"] = [MappedCudaRng(rng) for rng in recorded["cuda_rng"]]
    actual_load = torch.load

    def mapped_load(
        file: Path, *, map_location: torch.device, weights_only: bool
    ) -> dict[str, object]:
        assert file == path
        assert map_location.type == "cuda"
        assert weights_only is True
        return mapped

    restored: list[torch.Tensor] = []

    def capture_rng(states: list[torch.Tensor]) -> None:
        assert all(state.device.type == "cpu" for state in states)
        restored.extend(states)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "load", mapped_load)
        patch.setattr(torch.cuda, "set_rng_state_all", capture_rng)
        try:
            loaded = load_checkpoint(
                path,
                model,
                optimizer,
                scheduler,
                fingerprint="verified-bundle-and-config",
                device=torch.device("cuda"),
            )
        finally:
            torch.set_rng_state(original_rng)
    assert loaded["epoch"] == 1
    assert len(restored) == len(cuda_states)
    assert all(
        torch.equal(actual, expected)
        for actual, expected in zip(restored, cuda_states, strict=True)
    )
    assert torch.load is actual_load


def test_checkpoint_provenance_guards_run_before_cuda_rng_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "checkpoint.pt"
    model, optimizer, scheduler = _states()
    save_checkpoint(
        path,
        model,
        optimizer,
        scheduler,
        epoch=1,
        best_epoch=1,
        best_ap=0.25,
        stale_epochs=0,
        history=[],
        fingerprint="expected",
    )
    recorded = torch.load(path, map_location="cpu", weights_only=True)
    with monkeypatch.context() as patch:
        patch.setattr(torch, "load", lambda *_args, **_kwargs: recorded)
        patch.setattr(
            torch.cuda,
            "set_rng_state_all",
            lambda _: pytest.fail("Invalid provenance reached CUDA RNG restoration"),
        )
        with pytest.raises(HGNNContractError, match="fingerprint"):
            load_checkpoint(
                path,
                model,
                optimizer,
                scheduler,
                fingerprint="other",
                device=torch.device("cuda"),
            )
