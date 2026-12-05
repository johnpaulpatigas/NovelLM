"""Tests for the M3.4 AdamW builder and learning-rate scheduler."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from novellm.model import NovelLM, TransformerConfig
from novellm.training.optimizer import build_adamw_optimizer, unique_trainable_parameters
from novellm.training.scheduler import WarmupCosineScheduler
from novellm.training.transformer_config import TransformerTrainingConfig


def _model_config() -> TransformerConfig:
    return TransformerConfig(
        vocab_size=32,
        d_model=16,
        n_heads=4,
        d_ff=32,
        n_layers=2,
        max_seq_len=8,
        dropout=0.0,
        layer_norm_eps=1e-5,
        pad_token_id=0,
    )


def _training_config(tmp_path: Path, **overrides) -> TransformerTrainingConfig:
    values = {
        "epochs": 1,
        "batch_size": 2,
        "learning_rate": 3e-4,
        "weight_decay": 0.02,
        "adam_beta1": 0.8,
        "adam_beta2": 0.99,
        "adam_epsilon": 1e-7,
        "gradient_clip_norm": 1.0,
        "gradient_accumulation_steps": 1,
        "warmup_steps": 0,
        "lr_decay": "cosine",
        "min_lr_ratio": 0.0,
        "seed": 17,
        "device": "cpu",
        "checkpoint_dir": tmp_path,
        "checkpoint_interval": 0,
        "logging_interval": 1,
    }
    values.update(overrides)
    return TransformerTrainingConfig(**values)


def test_adamw_uses_unique_tied_parameters_and_configured_values(tmp_path: Path) -> None:
    model = NovelLM(_model_config(), tie_weights=True)
    config = _training_config(tmp_path)
    optimizer = build_adamw_optimizer(model, config)

    parameters = optimizer.param_groups[0]["params"]
    assert len(parameters) == len(list(model.parameters()))
    assert len({id(parameter) for parameter in parameters}) == len(parameters)
    assert any(parameter is model.token_embedding.weight for parameter in parameters)
    assert any(
        parameter is model.vocabulary_projection.bias for parameter in parameters
    )

    group = optimizer.param_groups[0]
    assert group["lr"] == pytest.approx(config.learning_rate)
    assert group["weight_decay"] == pytest.approx(config.weight_decay)
    assert group["betas"] == pytest.approx((config.adam_beta1, config.adam_beta2))
    assert group["eps"] == pytest.approx(config.adam_epsilon)


def test_unique_parameter_helper_deduplicates_shared_weights() -> None:
    model = NovelLM(_model_config(), tie_weights=True)
    unique = unique_trainable_parameters(model)
    assert len(unique) == len(list(model.parameters()))
    assert len({id(parameter) for parameter in unique}) == len(unique)


def test_zero_warmup_cosine_schedule_has_expected_values() -> None:
    parameter = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.SGD([parameter], lr=1.0)
    scheduler = WarmupCosineScheduler(
        optimizer, warmup_steps=0, total_steps=4, decay="cosine"
    )
    expected = [
        1.0,
        0.5 * (1.0 + math.cos(math.pi / 4.0)),
        0.5,
        0.5 * (1.0 + math.cos(3.0 * math.pi / 4.0)),
    ]
    observed = []
    for step in range(4):
        observed.append(scheduler.get_last_lr()[0])
        scheduler.step()
    assert observed == pytest.approx(expected)
    assert scheduler.get_last_lr()[0] == pytest.approx(0.0)


def test_warmup_then_cosine_and_minimum_ratio() -> None:
    parameter = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.SGD([parameter], lr=1.0)
    scheduler = WarmupCosineScheduler(
        optimizer,
        warmup_steps=2,
        total_steps=6,
        decay="cosine",
        min_lr_ratio=0.1,
    )
    assert scheduler.get_last_lr()[0] == pytest.approx(0.5)
    scheduler.step()
    assert scheduler.get_last_lr()[0] == pytest.approx(1.0)
    scheduler.step()
    assert scheduler.get_last_lr()[0] == pytest.approx(1.0)
    scheduler.step()
    expected = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi / 4.0))
    assert scheduler.get_last_lr()[0] == pytest.approx(expected)
    for _ in range(10):
        scheduler.step()
    assert scheduler.get_last_lr()[0] == pytest.approx(0.1)


def test_constant_decay_keeps_peak_rate_after_warmup() -> None:
    parameter = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.SGD([parameter], lr=2.0)
    scheduler = WarmupCosineScheduler(
        optimizer, warmup_steps=2, total_steps=5, decay="constant"
    )
    assert scheduler.get_last_lr()[0] == pytest.approx(1.0)
    scheduler.step()
    assert scheduler.get_last_lr()[0] == pytest.approx(2.0)
    for _ in range(10):
        scheduler.step()
    assert scheduler.get_last_lr()[0] == pytest.approx(2.0)


def test_scheduler_state_round_trips_and_resumes() -> None:
    parameter_a = torch.nn.Parameter(torch.zeros(()))
    optimizer_a = torch.optim.SGD([parameter_a], lr=1.0)
    scheduler_a = WarmupCosineScheduler(
        optimizer_a, warmup_steps=1, total_steps=5, decay="cosine", min_lr_ratio=0.2
    )
    for _ in range(3):
        scheduler_a.step()
    state = scheduler_a.state_dict()

    parameter_b = torch.nn.Parameter(torch.zeros(()))
    optimizer_b = torch.optim.SGD([parameter_b], lr=1.0)
    scheduler_b = WarmupCosineScheduler(
        optimizer_b, warmup_steps=1, total_steps=5, decay="cosine", min_lr_ratio=0.2
    )
    scheduler_b.load_state_dict(state)
    assert scheduler_b.last_epoch == scheduler_a.last_epoch
    assert scheduler_b.get_last_lr() == pytest.approx(scheduler_a.get_last_lr())
    scheduler_a.step()
    scheduler_b.step()
    assert scheduler_b.get_last_lr() == pytest.approx(scheduler_a.get_last_lr())


def test_scheduler_rejects_invalid_boundaries_and_mismatched_state() -> None:
    parameter = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.SGD([parameter], lr=1.0)
    with pytest.raises(ValueError, match="warmup_steps"):
        WarmupCosineScheduler(optimizer, warmup_steps=3, total_steps=2)
    with pytest.raises(ValueError, match="total_steps"):
        WarmupCosineScheduler(optimizer, warmup_steps=0, total_steps=0)
    with pytest.raises(ValueError, match="decay"):
        WarmupCosineScheduler(optimizer, warmup_steps=0, total_steps=2, decay="linear")
    with pytest.raises(ValueError, match="min_lr_ratio"):
        WarmupCosineScheduler(
            optimizer, warmup_steps=0, total_steps=2, min_lr_ratio=1.5
        )

    scheduler = WarmupCosineScheduler(optimizer, warmup_steps=0, total_steps=3)
    state = scheduler.state_dict()
    state["total_steps"] = 4
    with pytest.raises(ValueError, match="total steps"):
        scheduler.load_state_dict(state)
