"""Tests for miniature training-step execution."""

import pytest
import torch
from torch import nn

from scripts.environment import select_device
from scripts.test_training import run_training, training_step


def test_training_step_updates_random_model() -> None:
    torch.manual_seed(3)
    model = nn.Linear(5, 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    inputs = torch.randn(7, 5)
    targets = torch.randint(0, 3, (7,))
    before = [parameter.detach().clone() for parameter in model.parameters()]
    loss = training_step(model, optimizer, inputs, targets)
    assert torch.isfinite(torch.tensor(loss))
    assert any(not torch.equal(previous, current) for previous, current in zip(before, model.parameters()))
    assert all(parameter.grad is not None for parameter in model.parameters())
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters())


@pytest.mark.parametrize("device_name", ["cpu", "auto"])
def test_multistep_training_runs(device_name: str) -> None:
    losses = run_training(device_name, steps=3)
    assert len(losses) == 3
    assert all(torch.isfinite(torch.tensor(loss)) for loss in losses)


def test_training_can_run_on_mps_when_available() -> None:
    if not torch.backends.mps.is_available():
        pytest.skip("MPS hardware/runtime unavailable")
    losses = run_training("mps", steps=2)
    assert len(losses) == 2


def test_invalid_training_device_fails() -> None:
    with pytest.raises(ValueError, match="Unsupported device"):
        run_training("cuda", steps=1)


def test_unavailable_mps_training_fails_without_fallback() -> None:
    if torch.backends.mps.is_available():
        pytest.skip("MPS is available on this host")
    with pytest.raises(RuntimeError, match="explicitly requested"):
        run_training("mps", steps=1)


def test_training_rejects_zero_steps() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        run_training("cpu", steps=0)
