"""Tests for shared-data bigram evaluation, comparison, and reports."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

from novellm.data.splits import prepare_character_data
from novellm.evaluation.comparison import (
    evaluate_neural_model,
    evaluate_statistical_bigram,
    generation_comparison,
    run_bigram_comparison,
    summarize_report,
    write_evaluation_report,
)
from novellm.training.config import TrainingConfig
from novellm.training.engine import build_neural_bigram_engine

DOCUMENTS = ("abcabcabcabc", "defdefdefdef", "ghighighighi", "jkljkljkljkl")


def _config(checkpoint_dir: Path, **overrides: Any) -> TrainingConfig:
    values = {
        "steps": 8,
        "batch_size": 5,
        "learning_rate": 0.02,
        "weight_decay": 0.0,
        "validation_interval": 2,
        "evaluation_batch_count": None,
        "seed": 9,
        "device": "cpu",
        "scheduler": "cosine",
        "scheduler_steps": 20,
        "validation_fraction": 0.25,
        "checkpoint_dir": checkpoint_dir,
        "checkpoint_interval": 0,
    }
    values.update(overrides)
    return TrainingConfig(**values)


def _report(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    config = _config(tmp_path / "checkpoints", **overrides)
    return run_bigram_comparison(
        DOCUMENTS,
        config,
        smoothing=0.1,
        generation_start="a",
        generation_length=20,
    )


def test_comparison_uses_one_split_for_both_models(tmp_path: Path) -> None:
    report = _report(tmp_path)
    data = prepare_character_data(DOCUMENTS, validation_fraction=0.25, seed=9)
    statistics = report["dataset"]["statistics"]
    assert statistics["training_documents"] == len(data.train_documents)
    assert statistics["validation_documents"] == len(data.validation_documents)
    assert statistics["training_pairs"] == data.train_inputs.numel()
    assert statistics["validation_pairs"] == data.validation_inputs.numel()
    assert report["metrics"]["statistical_bigram"]["example_count"] == data.validation_inputs.numel()
    assert report["metrics"]["neural_bigram"]["example_count"] == data.validation_inputs.numel()

    statistical = evaluate_statistical_bigram(data, 0.1)
    assert statistical.model.vocabulary is data.vocabulary
    assert statistical.observed_transitions == data.train_inputs.numel()


def test_statistical_model_fits_only_training_documents(tmp_path: Path) -> None:
    report = _report(tmp_path)
    statistics = report["dataset"]["statistics"]
    assert (
        report["statistical_model"]["observed_transitions"]
        == statistics["training_pairs"]
    )
    assert (
        statistics["training_pairs"] + statistics["validation_pairs"]
        != report["statistical_model"]["observed_transitions"]
    )


def test_statistical_zero_probability_is_reported_without_dropping_examples(
    tmp_path: Path,
) -> None:
    data = prepare_character_data(DOCUMENTS, validation_fraction=0.25, seed=9)
    evaluation = evaluate_statistical_bigram(data, smoothing=0.0)
    assert evaluation.metrics.example_count == data.validation_inputs.numel()
    assert evaluation.metrics.zero_probability_examples > 0
    assert evaluation.metrics.cross_entropy is None
    assert "zero probability" in evaluation.metrics.reason


def test_neural_validation_has_no_gradient_updates_and_restores_mode(tmp_path: Path) -> None:
    data = prepare_character_data(DOCUMENTS, validation_fraction=0.25, seed=9)
    engine = build_neural_bigram_engine(data, _config(tmp_path / "checkpoints"))
    engine.model.train()
    before = {
        name: value.detach().clone() for name, value in engine.model.state_dict().items()
    }
    metrics = evaluate_neural_model(
        engine.model,
        data.validation_inputs,
        data.validation_targets,
        batch_size=4,
        device=engine.device,
    )
    assert metrics.example_count == data.validation_inputs.numel()
    assert engine.model.training
    assert all(
        torch.equal(before[name], value)
        for name, value in engine.model.state_dict().items()
    )


def test_checkpoint_evaluation_is_supported(tmp_path: Path) -> None:
    first = _report(tmp_path)
    checkpoint = Path(first["neural_model"]["checkpoint"])
    second = run_bigram_comparison(
        DOCUMENTS,
        _config(tmp_path / "second-checkpoints"),
        smoothing=0.1,
        checkpoint_path=checkpoint,
        generation_start="a",
        generation_length=20,
    )
    assert second["neural_model"]["trained_from_scratch"] is False
    assert second["runtime_seconds"]["neural_training"] is None
    assert second["metrics"]["neural_bigram"]["cross_entropy"] == pytest.approx(
        first["metrics"]["neural_bigram"]["cross_entropy"]
    )
    assert second["metrics"]["statistical_bigram"] == first["metrics"]["statistical_bigram"]


def test_generation_is_reproducible_with_fixed_configuration(tmp_path: Path) -> None:
    first = _report(tmp_path / "first")
    second = _report(tmp_path / "second")
    assert first["evaluation_id"] == second["evaluation_id"]
    assert first["generation"]["statistical_bigram"]["text"] == second["generation"][
        "statistical_bigram"
    ]["text"]
    assert first["generation"]["neural_bigram"]["text"] == second["generation"][
        "neural_bigram"
    ]["text"]
    assert first["generation"]["configuration"]["seed"] == 42


def test_report_contains_required_metadata_and_runtime(tmp_path: Path) -> None:
    report = _report(tmp_path)
    required = {
        "schema_version",
        "evaluation_id",
        "timestamp_utc",
        "dataset",
        "split",
        "random_seed",
        "statistical_model",
        "neural_model",
        "training_configuration",
        "evaluation_metric_units",
        "evaluation_protocol",
        "metrics",
        "generation",
        "runtime_seconds",
        "hardware",
        "limitations",
    }
    assert required.issubset(report)
    assert report["dataset"]["statistics"]["vocabulary_size"] > 0
    assert len(report["dataset"]["statistics"]["validation_pair_sha256"]) == 64
    assert report["dataset"]["vocabulary"]["characters"]
    assert report["statistical_model"]["parameter_count"] == (
        report["dataset"]["statistics"]["vocabulary_size"] ** 2
    )
    assert report["neural_model"]["embedding_dim"] == 64
    assert report["runtime_seconds"]["statistical_training"] >= 0
    assert report["runtime_seconds"]["neural_training"] >= 0
    assert report["runtime_seconds"]["neural_evaluation"] >= 0
    assert report["generation"]["statistical_bigram"]["text"]
    assert report["generation"]["neural_bigram"]["text"]
    assert "Evaluation ID" in summarize_report(report)


def test_report_json_round_trip_is_strict_and_complete(tmp_path: Path) -> None:
    report = _report(tmp_path)
    path = tmp_path / "report" / "comparison.json"
    written = write_evaluation_report(report, path)
    assert written == str(path)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded == report
    assert not (tmp_path / "report" / "comparison.json.tmp").exists()


def test_generation_comparison_records_early_stop_for_statistical_model(tmp_path: Path) -> None:
    data = prepare_character_data(DOCUMENTS, validation_fraction=0.25, seed=9)
    config = _config(tmp_path / "checkpoints")
    statistical = evaluate_statistical_bigram(data, smoothing=0.0)
    neural_eval = run_bigram_comparison(
        DOCUMENTS,
        config,
        smoothing=0.1,
        generation_start="a",
        generation_length=20,
    )
    from novellm.evaluation.comparison import NeuralBigramEvaluation
    from novellm.training.engine import load_neural_bigram_checkpoint

    model, vocabulary, _ = load_neural_bigram_checkpoint(
        neural_eval["neural_model"]["checkpoint"], device="cpu"
    )
    neural = NeuralBigramEvaluation(
        model=model,
        metrics=evaluate_neural_model(
            model,
            data.validation_inputs,
            data.validation_targets,
            4,
            torch.device("cpu"),
        ),
        training_seconds=0.0,
        evaluation_seconds=0.0,
        parameter_count=sum(parameter.numel() for parameter in model.parameters()),
        checkpoint_path=neural_eval["neural_model"]["checkpoint"],
        trained_from_scratch=True,
        device="cpu",
    )
    generation = generation_comparison(
        statistical, neural, vocabulary.size, "a", 20, 42, 1.0
    )
    assert generation["statistical_bigram"]["actual_length"] <= 20
    assert generation["neural_bigram"]["actual_length"] == 20
