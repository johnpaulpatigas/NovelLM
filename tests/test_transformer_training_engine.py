"""Tests for the M3.4 Transformer training, validation, and resume engine."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from novellm.dataset import batch_count, dataset_batches
from novellm.model import TransformerConfig, causal_language_model_loss
from novellm.training.checkpoint import (
    assert_checkpoint_compatible,
    checkpoint_metadata_summary,
    dataset_fingerprint,
    metadata_json,
    read_transformer_checkpoint,
    save_transformer_checkpoint,
)
from novellm.training.transformer_engine import (
    TransformerTrainingEngine,
    build_transformer_engine,
    load_transformer_engine,
    safe_perplexity,
)
from tests.fixtures.training_factory import (
    make_tiny_dataset,
    make_tiny_model_config,
    make_tiny_training_config,
)


def _make_engine(dataset=None, config=None, *, model_config=None):
    dataset = make_tiny_dataset() if dataset is None else dataset
    if config is None:
        config = make_tiny_training_config(
            Path("/tmp"),
            batch_size=2,
            gradient_accumulation_steps=2,
            warmup_steps=0,
            checkpoint_dir=Path("/tmp/novellm-test-checkpoints"),
            log_path=None,
        )
    model_config = (
        make_tiny_model_config(dataset) if model_config is None else model_config
    )
    return dataset, build_transformer_engine(
        dataset, config, model_config=model_config
    )


def test_engine_trains_logs_metrics_and_saves_checkpoint(tmp_path: Path) -> None:
    dataset = make_tiny_dataset()
    config = make_tiny_training_config(
        tmp_path,
        epochs=1,
        batch_size=2,
        gradient_accumulation_steps=2,
        warmup_steps=0,
        logging_interval=1,
    )
    engine = build_transformer_engine(
        dataset, config, model_config=make_tiny_model_config(dataset)
    )
    before = {
        name: tensor.detach().clone()
        for name, tensor in engine.model.state_dict().items()
    }

    records = engine.train()

    assert engine.epoch == 1
    assert engine.finished
    expected_updates = math.ceil(
        batch_count(dataset.train.sequence_count, config.batch_size)
        / config.gradient_accumulation_steps
    )
    assert engine.optimizer_updates == expected_updates
    assert engine.progress["micro_batches_seen"] == batch_count(
        dataset.train.sequence_count, config.batch_size
    )
    expected_tokens = sum(
        batch.target_token_count
        for batch in dataset_batches(
            dataset,
            "train",
            batch_size=config.batch_size,
            seed=config.seed,
            epoch=0,
            shuffle=True,
        )
    )
    assert engine.progress["tokens_seen"] == expected_tokens
    assert engine.progress["best_validation_loss"] is not None

    update_records = [record for record in records if record["event"] == "update"]
    epoch_records = [record for record in records if record["event"] == "epoch"]
    assert len(update_records) == expected_updates
    assert len(epoch_records) == 1
    for record in update_records:
        for key in (
            "learning_rate",
            "train_loss",
            "train_perplexity",
            "grad_norm",
            "valid_target_tokens",
            "micro_batches",
        ):
            assert key in record
        assert math.isfinite(record["train_loss"])
        assert record["train_perplexity"] == pytest.approx(
            math.exp(record["train_loss"])
        )

    epoch_record = epoch_records[0]
    for key in (
        "train_loss",
        "train_perplexity",
        "validation_loss",
        "validation_perplexity",
        "train_valid_target_tokens",
        "validation_valid_target_tokens",
        "epoch_duration_seconds",
        "validation_duration_seconds",
        "best_validation_loss",
    ):
        assert key in epoch_record
    assert math.isfinite(epoch_record["validation_loss"])
    assert epoch_record["epoch_duration_seconds"] >= 0.0
    assert epoch_record["validation_duration_seconds"] >= 0.0

    after = {
        name: tensor.detach().clone()
        for name, tensor in engine.model.state_dict().items()
    }
    assert any(not torch.equal(before[name], after[name]) for name in before)
    assert all(parameter.grad is None for parameter in engine.model.parameters())

    checkpoint = Path(config.checkpoint_dir) / "latest.pt"
    assert checkpoint.is_file()

    log_lines = Path(config.log_path).read_text(encoding="utf-8").splitlines()
    assert len(log_lines) == len(records)
    for line in log_lines:
        payload = json.loads(line)
        assert isinstance(payload, dict)
        assert "event" in payload
        assert "text" not in payload
        assert "tokens" not in payload
    assert engine.model.vocabulary_projection.weight is engine.model.token_embedding.weight


def test_gradient_accumulation_retains_final_incomplete_group(tmp_path: Path) -> None:
    dataset = make_tiny_dataset(train_sequences=7)
    config = make_tiny_training_config(
        tmp_path,
        epochs=1,
        batch_size=2,
        gradient_accumulation_steps=3,
        warmup_steps=0,
    )
    engine = build_transformer_engine(
        dataset, config, model_config=make_tiny_model_config(dataset)
    )
    micro_batches = batch_count(dataset.train.sequence_count, config.batch_size)
    assert micro_batches == 4
    assert config.effective_batch_size == 6

    observed_groups = []
    original_update = engine._update_group

    def recording_update(group):
        observed_groups.append(len(group))
        return original_update(group)

    engine._update_group = recording_update  # type: ignore[method-assign]
    engine.train()

    assert observed_groups == [3, 1]
    assert engine.optimizer_updates == 2
    assert engine.progress["micro_batches_seen"] == micro_batches
    expected_tokens = sum(
        batch.target_token_count
        for batch in dataset_batches(
            dataset,
            "train",
            batch_size=config.batch_size,
            seed=config.seed,
            epoch=0,
            shuffle=True,
        )
    )
    assert engine.progress["tokens_seen"] == expected_tokens


def test_validation_is_inference_only_and_restores_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = make_tiny_dataset()
    config = make_tiny_training_config(
        tmp_path, epochs=1, batch_size=2, gradient_accumulation_steps=2, warmup_steps=0
    )
    engine = build_transformer_engine(
        dataset, config, model_config=make_tiny_model_config(dataset)
    )
    engine.train(max_updates=1)
    engine.model.train()
    before = {
        name: tensor.detach().clone()
        for name, tensor in engine.model.state_dict().items()
    }
    scheduler_epoch = engine.scheduler.last_epoch
    scheduler_lr = engine.scheduler.get_last_lr()

    def forbidden(*args, **kwargs):
        raise AssertionError("Validation must not update the optimizer or scheduler.")

    monkeypatch.setattr(engine.optimizer, "step", forbidden)
    monkeypatch.setattr(engine.scheduler, "step", forbidden)
    result = engine.evaluate(validation_batch_limit=1)

    assert engine.model.training is True
    assert engine.scheduler.last_epoch == scheduler_epoch
    assert engine.scheduler.get_last_lr() == scheduler_lr
    assert result["valid_target_tokens"] > 0
    assert result["batches"] == 1
    assert math.isfinite(result["loss"])
    for name, tensor in engine.model.state_dict().items():
        assert torch.equal(before[name], tensor)
    assert all(parameter.grad is None for parameter in engine.model.parameters())


def test_non_finite_loss_is_detected_without_advancing_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = make_tiny_dataset()
    config = make_tiny_training_config(
        tmp_path,
        epochs=1,
        batch_size=2,
        gradient_accumulation_steps=2,
        warmup_steps=0,
        checkpoint_interval=1,
    )
    engine = build_transformer_engine(
        dataset, config, model_config=make_tiny_model_config(dataset)
    )

    def non_finite_loss(logits, target_ids, loss_mask=None):
        return logits.sum() * float("nan")

    monkeypatch.setattr(
        "novellm.training.transformer_engine.causal_language_model_loss",
        non_finite_loss,
    )
    with pytest.raises(FloatingPointError, match="non-finite loss"):
        engine.train()

    assert engine.optimizer_updates == 0
    assert engine.scheduler.last_epoch == 0
    assert engine.progress["epoch"] == 0
    assert engine.progress["batches_in_epoch"] == 0
    assert all(parameter.grad is None for parameter in engine.model.parameters())


def test_non_finite_gradient_is_detected_without_advancing_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class NaNBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            return value

        @staticmethod
        def backward(ctx, gradient):
            return gradient * float("nan")

    dataset = make_tiny_dataset()
    config = make_tiny_training_config(
        tmp_path, epochs=1, batch_size=2, gradient_accumulation_steps=2, warmup_steps=0
    )
    engine = build_transformer_engine(
        dataset, config, model_config=make_tiny_model_config(dataset)
    )
    real_loss = causal_language_model_loss

    def loss_with_nan_gradient(logits, target_ids, loss_mask=None):
        return NaNBackward.apply(real_loss(logits, target_ids, loss_mask))

    monkeypatch.setattr(
        "novellm.training.transformer_engine.causal_language_model_loss",
        loss_with_nan_gradient,
    )
    with pytest.raises(FloatingPointError, match="non-finite gradient"):
        engine.train()

    assert engine.optimizer_updates == 0
    assert engine.scheduler.last_epoch == 0
    assert all(parameter.grad is None for parameter in engine.model.parameters())


def test_resume_mid_epoch_matches_uninterrupted_run(tmp_path: Path) -> None:
    dataset = make_tiny_dataset(train_sequences=9)
    config = make_tiny_training_config(
        tmp_path,
        epochs=2,
        batch_size=2,
        gradient_accumulation_steps=2,
        warmup_steps=1,
        logging_interval=10,
    )
    model_config = make_tiny_model_config(dataset)

    uninterrupted = build_transformer_engine(
        dataset, config, model_config=model_config
    )
    uninterrupted.train()
    expected_state = {
        name: tensor.detach().clone()
        for name, tensor in uninterrupted.model.state_dict().items()
    }

    interrupted = build_transformer_engine(dataset, config, model_config=model_config)
    interrupted.train(max_updates=1)
    checkpoint = Path(config.checkpoint_dir) / "latest.pt"
    assert checkpoint.is_file()
    payload = read_transformer_checkpoint(checkpoint)
    assert payload["progress"]["epoch"] == 0
    assert payload["progress"]["batches_in_epoch"] == 2
    assert payload["progress"]["optimizer_updates"] == 1

    resumed = load_transformer_engine(checkpoint, dataset, device="cpu")
    assert resumed.progress["optimizer_updates"] == 1
    resumed.train()

    assert resumed.epoch == 2
    assert resumed.optimizer_updates == uninterrupted.optimizer_updates
    assert resumed.progress["tokens_seen"] == uninterrupted.progress["tokens_seen"]
    for name, tensor in resumed.model.state_dict().items():
        assert torch.allclose(tensor, expected_state[name], atol=1e-8, rtol=0.0), name


def test_resume_after_completed_epochs_extends_lr_schedule(tmp_path: Path) -> None:
    dataset = make_tiny_dataset(train_sequences=9)
    config = make_tiny_training_config(
        tmp_path,
        epochs=1,
        batch_size=2,
        gradient_accumulation_steps=2,
        warmup_steps=1,
        logging_interval=100,
    )
    model_config = make_tiny_model_config(dataset)
    engine = build_transformer_engine(dataset, config, model_config=model_config)
    engine.train()
    assert engine.finished
    checkpoint = Path(config.checkpoint_dir) / "latest.pt"
    payload = read_transformer_checkpoint(checkpoint)
    saved_steps = int(payload["scheduler_state"]["total_steps"])

    extended = load_transformer_engine(
        checkpoint,
        dataset,
        device="cpu",
        config_overrides={"epochs": 2},
    )
    assert extended.scheduler.total_steps == saved_steps * 2
    assert extended.total_optimizer_steps == saved_steps * 2
    assert not extended.finished
    extended.train()
    assert extended.epoch == 2
    assert extended.optimizer_updates == saved_steps * 2


def test_resume_allows_batch_size_change_at_epoch_boundary(tmp_path: Path) -> None:
    dataset = make_tiny_dataset(train_sequences=9)
    config = make_tiny_training_config(
        tmp_path,
        epochs=1,
        batch_size=2,
        gradient_accumulation_steps=2,
        warmup_steps=0,
        logging_interval=100,
    )
    engine = build_transformer_engine(
        dataset, config, model_config=make_tiny_model_config(dataset)
    )
    engine.train()
    checkpoint = Path(config.checkpoint_dir) / "latest.pt"
    payload = read_transformer_checkpoint(checkpoint)
    assert payload["progress"]["batches_in_epoch"] == 0

    resumed = load_transformer_engine(
        checkpoint,
        dataset,
        device="cpu",
        config_overrides={
            "epochs": 2,
            "batch_size": 3,
            "gradient_accumulation_steps": 1,
        },
    )
    assert resumed.config.batch_size == 3
    assert resumed.config.gradient_accumulation_steps == 1


def test_checkpoint_rejects_incompatible_model_data_and_config(tmp_path: Path) -> None:
    dataset = make_tiny_dataset()
    config = make_tiny_training_config(
        tmp_path, epochs=1, batch_size=2, gradient_accumulation_steps=2, warmup_steps=0
    )
    engine = build_transformer_engine(
        dataset, config, model_config=make_tiny_model_config(dataset)
    )
    engine.train(max_updates=1)
    checkpoint = Path(config.checkpoint_dir) / "latest.pt"
    payload = read_transformer_checkpoint(checkpoint)

    other_dataset = make_tiny_dataset(seed=99)
    with pytest.raises(ValueError, match="dataset tokens or splits"):
        assert_checkpoint_compatible(
            payload,
            model_config=engine.model.config,
            dataset=other_dataset,
            training_config=config,
        )

    with pytest.raises(ValueError, match="model architecture"):
        assert_checkpoint_compatible(
            payload,
            model_config=TransformerConfig(
                vocab_size=dataset.tokenizer.vocab_size,
                d_model=32,
                n_heads=4,
                d_ff=64,
                n_layers=1,
                max_seq_len=dataset.config.context_length,
                dropout=0.0,
                pad_token_id=dataset.pad_token_id,
            ),
            dataset=dataset,
            training_config=config,
        )

    changed_training = make_tiny_training_config(
        tmp_path / "other",
        epochs=1,
        batch_size=2,
        gradient_accumulation_steps=2,
        warmup_steps=0,
        learning_rate=1e-3,
    )
    with pytest.raises(ValueError, match="learning_rate"):
        assert_checkpoint_compatible(
            payload,
            model_config=engine.model.config,
            dataset=dataset,
            training_config=changed_training,
        )

    tokenizer_mismatch = dict(payload)
    tokenizer_identity = dict(payload["tokenizer_identity"])
    tokenizer_identity["sha256"] = "0" * 64
    tokenizer_mismatch["tokenizer_identity"] = tokenizer_identity
    with pytest.raises(ValueError, match="tokenizer identity"):
        assert_checkpoint_compatible(
            tokenizer_mismatch,
            model_config=engine.model.config,
            dataset=dataset,
            training_config=config,
        )


def test_corrupt_or_malformed_checkpoints_are_rejected(tmp_path: Path) -> None:
    dataset = make_tiny_dataset()
    config = make_tiny_training_config(
        tmp_path, epochs=1, batch_size=2, gradient_accumulation_steps=2, warmup_steps=0
    )
    engine = build_transformer_engine(
        dataset, config, model_config=make_tiny_model_config(dataset)
    )
    payload = engine.checkpoint_payload()

    missing = dict(payload)
    del missing["progress"]
    with pytest.raises(ValueError, match="missing required fields"):
        save_transformer_checkpoint(tmp_path / "missing.pt", missing)

    wrong_version = dict(payload)
    wrong_version["format_version"] = 999
    with pytest.raises(ValueError, match="format version"):
        save_transformer_checkpoint(tmp_path / "version.pt", wrong_version)

    malformed_progress = dict(payload)
    progress = dict(payload["progress"])
    progress["optimizer_updates"] = -1
    malformed_progress["progress"] = progress
    with pytest.raises(ValueError, match="optimizer_updates"):
        save_transformer_checkpoint(tmp_path / "progress.pt", malformed_progress)

    garbage = tmp_path / "garbage.pt"
    garbage.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="Could not read"):
        read_transformer_checkpoint(garbage)

    wrong_format = tmp_path / "wrong-format.pt"
    torch.save({"format": "other", "format_version": 1}, wrong_format)
    with pytest.raises(ValueError, match="Checkpoint format"):
        read_transformer_checkpoint(wrong_format)


def test_checkpoint_metadata_excludes_model_tensors_and_text(tmp_path: Path) -> None:
    dataset = make_tiny_dataset()
    config = make_tiny_training_config(
        tmp_path, epochs=1, batch_size=2, gradient_accumulation_steps=2, warmup_steps=0
    )
    engine = build_transformer_engine(
        dataset, config, model_config=make_tiny_model_config(dataset)
    )
    payload = engine.checkpoint_payload()
    summary = checkpoint_metadata_summary(payload)
    assert "model_state" not in summary
    assert "optimizer_state" not in summary
    assert summary["dataset_identity"]["fingerprint"] == dataset_fingerprint(dataset)
    assert summary["tokenizer_identity"]["sha256"] == dataset.tokenizer.sha256
    serialized = metadata_json(payload)
    assert "model_state" not in serialized
    assert "optimizer_state" not in serialized
    assert "input_ids" not in serialized
    assert "target_ids" not in serialized


def test_safe_perplexity_handles_large_and_invalid_losses() -> None:
    assert safe_perplexity(0.0) == pytest.approx(1.0)
    assert safe_perplexity(math.log(4.0)) == pytest.approx(4.0)
    saturated = safe_perplexity(10_000.0)
    assert math.isfinite(saturated)
    assert saturated == pytest.approx(math.exp(709.0))
    with pytest.raises(ValueError):
        safe_perplexity(-1.0)
    with pytest.raises(ValueError):
        safe_perplexity(float("inf"))


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS hardware/runtime unavailable"
)
def test_optional_mps_training_and_cpu_checkpoint_portability(tmp_path: Path) -> None:
    dataset = make_tiny_dataset()
    config = make_tiny_training_config(
        tmp_path,
        epochs=1,
        batch_size=2,
        gradient_accumulation_steps=1,
        warmup_steps=0,
        device="mps",
        checkpoint_interval=0,
    )
    engine = build_transformer_engine(
        dataset, config, model_config=make_tiny_model_config(dataset)
    )
    records = engine.train()
    assert records
    assert engine.optimizer_updates == batch_count(
        dataset.train.sequence_count, config.batch_size
    )
    assert engine.progress["best_validation_loss"] is not None
    assert all(
        math.isfinite(record["train_loss"])
        for record in records
        if record["event"] in ("update", "epoch")
    )

    checkpoint = Path(config.checkpoint_dir) / "latest.pt"
    cpu_engine = load_transformer_engine(checkpoint, dataset, device="cpu")
    assert cpu_engine.device.type == "cpu"
    result = cpu_engine.evaluate()
    assert math.isfinite(result["loss"])
    assert all(
        tensor.device.type == "cpu"
        for tensor in cpu_engine.model.state_dict().values()
    )
