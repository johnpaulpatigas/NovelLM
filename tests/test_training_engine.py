"""Tests for M1.4 splitting, batching, training, and checkpoint resume."""

import math
import random
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

from novellm.data.splits import prepare_character_data, split_documents
from novellm.models.neural_bigram import NeuralBigramModel
from novellm.training.batching import StatefulBatchSampler
from novellm.training.config import TrainingConfig
from novellm.training.engine import (
    TrainingEngine,
    build_neural_bigram_engine,
    load_neural_bigram_checkpoint,
    read_checkpoint,
)


def _data() -> Any:
    return prepare_character_data(
        ["abcabcabcabc", "defdefdefdef", "ghighighighi", "jkljkljkljkl"],
        validation_fraction=0.25,
        seed=9,
    )


def _config(
    checkpoint_dir: Path,
    **overrides: Any,
) -> TrainingConfig:
    values = {
        "steps": 8,
        "batch_size": 5,
        "learning_rate": 0.02,
        "weight_decay": 0.0,
        "validation_interval": 2,
        "evaluation_batch_count": None,
        "seed": 31,
        "device": "cpu",
        "scheduler": "cosine",
        "scheduler_steps": 20,
        "validation_fraction": 0.25,
        "checkpoint_dir": checkpoint_dir,
        "checkpoint_interval": 0,
    }
    values.update(overrides)
    return TrainingConfig(**values)


def _loss_history(history: list[dict[str, Any]]) -> list[tuple[float, Any]]:
    return [(item["training_loss"], item["validation_loss"]) for item in history]


def test_single_document_split_excludes_cross_boundary_pair() -> None:
    data = prepare_character_data("abcdefghij", validation_fraction=0.2, seed=4)
    assert data.train_documents == ("abcdefgh",)
    assert data.validation_documents == ("ij",)
    vocabulary = data.vocabulary
    ids = {character: index for index, character in enumerate(vocabulary.characters)}
    train_pairs = set(zip(data.train_inputs.tolist(), data.train_targets.tolist()))
    assert (ids["h"], ids["i"]) not in train_pairs
    assert list(zip(data.validation_inputs.tolist(), data.validation_targets.tolist())) == [
        (ids["i"], ids["j"])
    ]


def test_document_split_is_deterministic_and_keeps_sources_disjoint() -> None:
    documents = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot"]
    first = split_documents(documents, validation_fraction=0.33, seed=12)
    second = split_documents(documents, validation_fraction=0.33, seed=12)
    assert first == second
    assert set(first[0]).isdisjoint(first[1])
    assert set(first[0] + first[1]) == set(documents)


def test_multiple_document_pairs_never_cross_document_edges() -> None:
    data = prepare_character_data(
        ["abc", "def", "ghi", "jkl"], validation_fraction=0.25, seed=2
    )
    assert data.train_inputs.numel() == sum(len(doc) - 1 for doc in data.train_documents)
    assert data.validation_inputs.numel() == sum(
        len(doc) - 1 for doc in data.validation_documents
    )
    assert set(data.train_documents).isdisjoint(data.validation_documents)


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1, 1.1, float("nan")])
def test_invalid_validation_fraction_is_rejected(fraction: float) -> None:
    with pytest.raises(ValueError, match="strictly between"):
        split_documents("abcdef", validation_fraction=fraction)


@pytest.mark.parametrize("source", ["", "abc", [], [""]])
def test_empty_or_insufficient_source_data_is_rejected(source: Any) -> None:
    with pytest.raises(ValueError, match="empty corpus|at least four"):
        split_documents(source)


def test_non_text_documents_are_rejected() -> None:
    with pytest.raises(TypeError, match="Every corpus document must be text"):
        split_documents(["valid", 2])  # type: ignore[list-item]


def test_multiple_documents_without_pairs_are_rejected_explicitly() -> None:
    with pytest.raises(ValueError, match="no next-character pairs"):
        prepare_character_data(["a", "b"], validation_fraction=0.5, seed=1)


def test_batch_sampler_keeps_final_incomplete_batch_and_shuffles_repeatably() -> None:
    first = StatefulBatchSampler(sample_count=10, batch_size=4, seed=8)
    second = StatefulBatchSampler(sample_count=10, batch_size=4, seed=8)
    first_batches = [first.next_indices() for _ in range(3)]
    second_batches = [second.next_indices() for _ in range(3)]
    assert [len(batch) for batch in first_batches] == [4, 4, 2]
    assert all(torch.equal(left, right) for left, right in zip(first_batches, second_batches))
    assert sorted(torch.cat(first_batches).tolist()) == list(range(10))


def test_training_config_validates_values_and_scheduler_settings(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        TrainingConfig(steps=0)
    with pytest.raises(ValueError, match="Batch size"):
        TrainingConfig(batch_size=0)
    with pytest.raises(ValueError, match="Learning rate"):
        TrainingConfig(learning_rate=float("nan"))
    with pytest.raises(ValueError, match="Weight decay"):
        TrainingConfig(weight_decay=-1.0)
    with pytest.raises(ValueError, match="scheduler_steps"):
        TrainingConfig(scheduler=None, scheduler_steps=5)
    with pytest.raises(ValueError, match="Scheduler duration"):
        TrainingConfig(scheduler_steps=0)
    with pytest.raises(ValueError, match="Device"):
        TrainingConfig(device="cuda")
    with pytest.raises(ValueError, match="Checkpoint directory"):
        TrainingConfig(checkpoint_dir=None)  # type: ignore[arg-type]


def test_cpu_training_uses_minibatches_and_decreases_loss(tmp_path: Path) -> None:
    data = prepare_character_data(
        ["abcabcabcabcabcabc", "abcabcabcabcabcabc"],
        validation_fraction=0.5,
        seed=5,
    )
    config = _config(tmp_path, steps=30, batch_size=4, scheduler_steps=30)
    engine = build_neural_bigram_engine(data, config)
    initial_loss = engine.training_loss()
    history = engine.train()
    assert len(history) == 30
    assert engine.global_step == 30
    assert history[0]["training_loss"] > history[-1]["training_loss"]
    assert engine.training_loss() < initial_loss
    assert history[-1]["validation_loss"] is not None
    assert all(item["step"] == index for index, item in enumerate(history, start=1))


def test_validation_does_not_change_parameters_and_restores_model_mode(tmp_path: Path) -> None:
    data = _data()
    engine = build_neural_bigram_engine(data, _config(tmp_path))
    engine.model.train()
    before = {name: value.detach().clone() for name, value in engine.model.state_dict().items()}
    value = engine.evaluate()
    assert torch.isfinite(torch.tensor(value))
    assert engine.model.training
    assert all(
        torch.equal(before[name], value)
        for name, value in engine.model.state_dict().items()
    )


def test_validation_restores_evaluation_mode_when_that_was_previous(tmp_path: Path) -> None:
    engine = build_neural_bigram_engine(_data(), _config(tmp_path))
    engine.model.eval()
    engine.evaluate()
    assert not engine.model.training


def test_validation_can_limit_number_of_batches(tmp_path: Path) -> None:
    engine = build_neural_bigram_engine(
        _data(), _config(tmp_path, batch_size=4, evaluation_batch_count=2)
    )
    limited = engine.evaluate()
    explicit_limit = engine.evaluate(batch_count=2)
    one_batch = engine.evaluate(batch_count=1)
    all_batches = engine.evaluate(batch_count=100)
    assert math.isfinite(limited)
    assert math.isfinite(one_batch)
    assert limited == pytest.approx(explicit_limit)
    assert one_batch != pytest.approx(limited)
    assert limited != pytest.approx(all_batches)


def test_scheduler_changes_lr_and_can_be_disabled(tmp_path: Path) -> None:
    enabled = build_neural_bigram_engine(
        _data(), _config(tmp_path / "enabled", steps=3, scheduler_steps=10)
    )
    initial_lr = enabled.optimizer.param_groups[0]["lr"]
    enabled.train(steps=2)
    assert enabled.scheduler is not None
    assert enabled.optimizer.param_groups[0]["lr"] != initial_lr
    assert enabled.scheduler.last_epoch == 2

    disabled = build_neural_bigram_engine(
        _data(), _config(tmp_path / "disabled", scheduler=None, scheduler_steps=None)
    )
    assert disabled.scheduler is None


def test_non_finite_training_loss_fails_clearly(tmp_path: Path, monkeypatch: Any) -> None:
    engine = build_neural_bigram_engine(_data(), _config(tmp_path))

    def non_finite_forward(inputs: torch.Tensor) -> torch.Tensor:
        return torch.full(
            (inputs.shape[0], engine.model.vocab_size), float("nan"), device=engine.device
        )

    monkeypatch.setattr(engine.model, "forward", non_finite_forward)
    with pytest.raises(FloatingPointError, match="non-finite loss"):
        engine.train(steps=1)


def test_non_finite_validation_loss_fails_clearly_and_restores_mode(
    tmp_path: Path, monkeypatch: Any
) -> None:
    engine = build_neural_bigram_engine(_data(), _config(tmp_path))
    engine.model.train()

    def non_finite_forward(inputs: torch.Tensor) -> torch.Tensor:
        return torch.full(
            (inputs.shape[0], engine.model.vocab_size), float("nan"), device=engine.device
        )

    monkeypatch.setattr(engine.model, "forward", non_finite_forward)
    with pytest.raises(FloatingPointError, match="non-finite loss"):
        engine.evaluate()
    assert engine.model.training


def test_explicit_unavailable_mps_is_rejected_without_fallback(tmp_path: Path) -> None:
    if torch.backends.mps.is_available():
        pytest.skip("MPS is available on this host")
    with pytest.raises(RuntimeError, match="MPS was explicitly requested"):
        build_neural_bigram_engine(_data(), _config(tmp_path, device="mps"))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS hardware/runtime unavailable")
def test_mps_training_runs_when_available(tmp_path: Path) -> None:
    engine = build_neural_bigram_engine(_data(), _config(tmp_path, device="mps", steps=2))
    history = engine.train()
    assert len(history) == 2
    assert all(torch.isfinite(torch.tensor(item["training_loss"])) for item in history)


def test_training_history_repeats_for_same_cpu_seed(tmp_path: Path) -> None:
    data = _data()
    config = _config(tmp_path / "first", steps=8)
    first = build_neural_bigram_engine(data, config)
    first_history = first.train()
    second_config = replace(config, checkpoint_dir=tmp_path / "second")
    second = build_neural_bigram_engine(data, second_config)
    second_history = second.train()
    for (train_a, val_a), (train_b, val_b) in zip(
        _loss_history(first_history), _loss_history(second_history)
    ):
        assert train_a == pytest.approx(train_b, abs=1e-8)
        if val_a is None:
            assert val_b is None
        else:
            assert val_a == pytest.approx(val_b, abs=1e-8)


def test_checkpoint_restores_model_optimizer_scheduler_and_rng(tmp_path: Path) -> None:
    data = _data()
    config = _config(tmp_path, steps=4)
    original = build_neural_bigram_engine(data, config)
    original.train()
    checkpoint = tmp_path / "saved.pt"
    original.save_checkpoint(str(checkpoint))
    expected_python_random = random.random()
    expected_torch_random = torch.rand(1)

    restored = build_neural_bigram_engine(data, config)
    restored.load_checkpoint(str(checkpoint))
    assert restored.global_step == original.global_step
    assert restored.scheduler is not None
    assert original.scheduler is not None
    assert restored.scheduler.state_dict() == original.scheduler.state_dict()
    assert restored.optimizer.state_dict()["state"].keys() == original.optimizer.state_dict()["state"].keys()
    assert random.random() == expected_python_random
    assert torch.equal(torch.rand(1), expected_torch_random)
    inputs = torch.tensor([0, 1, 2], dtype=torch.long)
    assert torch.equal(original.model(inputs), restored.model(inputs))


def test_checkpoint_load_model_bundle_and_output_equivalence(tmp_path: Path) -> None:
    data = _data()
    engine = build_neural_bigram_engine(data, _config(tmp_path, steps=2))
    engine.train()
    loaded_model, loaded_vocabulary, payload = load_neural_bigram_checkpoint(
        str(tmp_path / "latest.pt"), device="cpu"
    )
    assert loaded_vocabulary.characters == data.vocabulary.characters
    assert payload["global_step"] == 2
    test_ids = torch.tensor([0, 1, 2], dtype=torch.long)
    assert torch.equal(engine.model(test_ids), loaded_model(test_ids))


def test_checkpoint_rejects_vocabulary_mismatch(tmp_path: Path) -> None:
    first_data = _data()
    config = _config(tmp_path, steps=1)
    first = build_neural_bigram_engine(first_data, config)
    first.train()
    other_data = prepare_character_data(
        ["mnopmnop", "qrstqrst"], validation_fraction=0.5, seed=9
    )
    other = build_neural_bigram_engine(other_data, config)
    with pytest.raises(ValueError, match="vocabulary does not match"):
        other.load_checkpoint(str(tmp_path / "latest.pt"))


def test_checkpoint_rejects_training_data_mismatch_even_with_shared_vocab(
    tmp_path: Path,
) -> None:
    data = _data()
    config = _config(tmp_path, steps=1)
    engine = build_neural_bigram_engine(data, config)
    engine.train()
    altered_data = prepare_character_data(
        ["abcabcabca", "defdefdefde", "ghighighigh", "jkljkljkljk"],
        validation_fraction=0.25,
        seed=9,
    )
    altered = build_neural_bigram_engine(altered_data, config)
    with pytest.raises(ValueError, match="documents do not match"):
        altered.load_checkpoint(str(tmp_path / "latest.pt"))


def test_checkpoint_rejects_architecture_mismatch(tmp_path: Path) -> None:
    data = _data()
    config = _config(tmp_path, steps=1)
    engine = build_neural_bigram_engine(data, config)
    engine.train()
    path = tmp_path / "wrong_architecture.pt"
    payload = read_checkpoint(str(tmp_path / "latest.pt"))
    payload["model_config"]["embedding_dim"] = 32
    torch.save(payload, path)
    restored = build_neural_bigram_engine(data, config)
    with pytest.raises(ValueError, match="architecture"):
        restored.load_checkpoint(str(path))


def test_malformed_checkpoint_has_useful_error(tmp_path: Path) -> None:
    path = tmp_path / "malformed.pt"
    torch.save({"not": "a checkpoint"}, path)
    with pytest.raises(ValueError, match="unsupported format version"):
        read_checkpoint(str(path))
    with pytest.raises(ValueError, match="Could not read"):
        read_checkpoint(str(tmp_path / "missing.pt"))


def test_resuming_matches_uninterrupted_cpu_training(tmp_path: Path) -> None:
    data = _data()
    full_config = _config(tmp_path / "full", steps=8)
    full = build_neural_bigram_engine(data, full_config)
    full_history = full.train(steps=8)

    resume_config = _config(tmp_path / "resume", steps=8)
    first_half = build_neural_bigram_engine(data, resume_config)
    first_history = first_half.train(steps=4)
    second_half = build_neural_bigram_engine(data, resume_config)
    second_half.load_checkpoint(str(tmp_path / "resume" / "latest.pt"))
    resumed_history = second_half.train(steps=4)

    combined_history = first_history + resumed_history
    assert _loss_history(combined_history) == pytest.approx(
        _loss_history(full_history), abs=1e-8
    )
    assert all(
        torch.allclose(full.model.state_dict()[name], second_half.model.state_dict()[name])
        for name in full.model.state_dict()
    )
