"""Tests for M3.4 Transformer training configuration and reproducibility."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
import torch

from novellm.training.reproducibility import (
    capture_rng_state,
    restore_rng_state,
    seed_everything,
)
from novellm.training.transformer_config import TransformerTrainingConfig


def _config(**overrides):
    values = {
        "epochs": 2,
        "batch_size": 4,
        "learning_rate": 3e-4,
        "weight_decay": 0.01,
        "adam_beta1": 0.9,
        "adam_beta2": 0.999,
        "adam_epsilon": 1e-8,
        "gradient_clip_norm": 1.0,
        "gradient_accumulation_steps": 2,
        "warmup_steps": 3,
        "lr_decay": "cosine",
        "min_lr_ratio": 0.1,
        "seed": 17,
        "device": "cpu",
        "deterministic": False,
        "checkpoint_interval": 5,
        "logging_interval": 2,
        "checkpoint_dir": Path("checkpoints/test"),
        "log_path": Path("logs/test.jsonl"),
        "validation_batch_limit": None,
    }
    values.update(overrides)
    return TransformerTrainingConfig(**values)


def test_default_config_is_valid() -> None:
    config = TransformerTrainingConfig()
    assert config.effective_batch_size == config.batch_size
    assert config.device == "auto"
    assert config.warmup_steps == 0


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"epochs": 0}, "epochs"),
        ({"batch_size": 0}, "batch_size"),
        ({"learning_rate": 0.0}, "learning_rate"),
        ({"learning_rate": float("nan")}, "learning_rate"),
        ({"weight_decay": -1.0}, "weight_decay"),
        ({"adam_beta1": 1.0}, "adam_beta1"),
        ({"adam_beta2": -0.1}, "adam_beta2"),
        ({"adam_epsilon": 0.0}, "adam_epsilon"),
        ({"gradient_clip_norm": 0.0}, "gradient_clip_norm"),
        ({"gradient_accumulation_steps": 0}, "gradient_accumulation_steps"),
        ({"warmup_steps": -1}, "warmup_steps"),
        ({"lr_decay": "linear"}, "lr_decay"),
        ({"min_lr_ratio": 1.1}, "min_lr_ratio"),
        ({"seed": 1.5}, "seed"),
        ({"device": "cuda"}, "device"),
        ({"deterministic": 1}, "deterministic"),
        ({"checkpoint_interval": -1}, "checkpoint_interval"),
        ({"logging_interval": 0}, "logging_interval"),
        ({"checkpoint_dir": ""}, "checkpoint_dir"),
        ({"log_path": ""}, "log_path"),
        ({"validation_batch_limit": 0}, "validation_batch_limit"),
    ],
)
def test_invalid_configuration_is_rejected(overrides, message) -> None:
    with pytest.raises(ValueError, match=message):
        _config(**overrides)


def test_schedule_bounds_are_validated() -> None:
    config = _config(warmup_steps=4)
    with pytest.raises(ValueError, match="warmup_steps"):
        config.validate_schedule_bounds(4)
    config.validate_schedule_bounds(5)


def test_configuration_round_trips_through_dict(tmp_path: Path) -> None:
    config = _config(checkpoint_dir=tmp_path / "checkpoints", log_path=None)
    restored = TransformerTrainingConfig.from_dict(config.to_dict())
    assert restored == config
    assert isinstance(restored.checkpoint_dir, Path)
    assert restored.log_path is None


def test_invalid_metadata_is_rejected() -> None:
    with pytest.raises(ValueError, match="invalid Transformer"):
        TransformerTrainingConfig.from_dict({"epochs": 0})
    with pytest.raises(ValueError, match="must be an object"):
        TransformerTrainingConfig.from_dict([])  # type: ignore[arg-type]


def test_seed_everything_repeats_python_numpy_and_torch_draws() -> None:
    numpy = pytest.importorskip("numpy")
    seed_everything(123)
    first = (random.random(), float(numpy.random.rand()), float(torch.rand(1)))
    seed_everything(123)
    second = (random.random(), float(numpy.random.rand()), float(torch.rand(1)))
    assert first == second


def test_seed_everything_repeats_available_mps_draws() -> None:
    if not torch.backends.mps.is_available():
        pytest.skip("MPS hardware/runtime unavailable")
    seed_everything(321)
    first = torch.rand(4, device="mps")
    seed_everything(321)
    second = torch.rand(4, device="mps")
    assert torch.equal(first, second)


def test_capture_and_restore_rng_state_round_trips() -> None:
    numpy = pytest.importorskip("numpy")
    seed_everything(77)
    state = capture_rng_state()
    expected = (random.random(), float(numpy.random.rand()), float(torch.rand(1)))

    # Advance all generators before restoring.
    random.random()
    numpy.random.rand()
    torch.rand(1)

    restore_rng_state(state, device="cpu")
    actual = (random.random(), float(numpy.random.rand()), float(torch.rand(1)))
    assert actual == expected


def test_restore_rng_state_rejects_malformed_state() -> None:
    with pytest.raises(ValueError, match="must be an object"):
        restore_rng_state([])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Python RNG"):
        restore_rng_state({"torch_cpu": torch.get_rng_state()})
    with pytest.raises(ValueError, match="CPU RNG"):
        restore_rng_state({"python": random.getstate()})
