"""Tests for reusable next-character evaluation metrics."""

import math

import pytest
import torch

from novellm.evaluation.metrics import (
    evaluate_log_probabilities,
    evaluate_logits,
    evaluate_probabilities,
    perplexity_from_cross_entropy,
    top1_accuracy,
)


def test_cross_entropy_and_accuracy_match_manual_probabilities() -> None:
    probabilities = [[0.5, 0.5], [0.25, 0.75]]
    metrics = evaluate_probabilities(probabilities, [0, 1])
    expected_nll = (-math.log(0.5) - math.log(0.75)) / 2.0
    assert metrics.example_count == 2
    assert metrics.total_negative_log_likelihood == pytest.approx(
        -math.log(0.5) - math.log(0.75)
    )
    assert metrics.mean_negative_log_likelihood == pytest.approx(expected_nll)
    assert metrics.cross_entropy == pytest.approx(expected_nll)
    assert metrics.perplexity == pytest.approx(math.exp(expected_nll))
    assert metrics.accuracy == pytest.approx(1.0)
    assert metrics.zero_probability_examples == 0
    assert metrics.reason is None


def test_top1_accuracy_uses_first_index_for_ties() -> None:
    assert top1_accuracy([[0.4, 0.4, 0.2]], [0]) == 1.0
    assert top1_accuracy([[0.4, 0.4, 0.2]], [1]) == 0.0


def test_log_probability_evaluation_is_equivalent_to_probabilities() -> None:
    probabilities = [[0.8, 0.2], [0.1, 0.9]]
    log_probabilities = [[math.log(value) for value in row] for row in probabilities]
    from_probabilities = evaluate_probabilities(probabilities, [0, 1])
    from_logs = evaluate_log_probabilities(log_probabilities, [1, 0])
    assert from_logs.cross_entropy == pytest.approx(
        evaluate_probabilities(probabilities, [1, 0]).cross_entropy
    )
    assert from_logs.cross_entropy != pytest.approx(from_probabilities.cross_entropy)


def test_empty_dataset_returns_explicit_undefined_metrics() -> None:
    metrics = evaluate_probabilities([], [])
    assert metrics.example_count == 0
    assert metrics.cross_entropy is None
    assert metrics.perplexity is None
    assert metrics.accuracy is None
    assert metrics.zero_probability_examples == 0
    assert "No validation examples" in metrics.reason


def test_zero_probability_is_reported_not_discarded() -> None:
    metrics = evaluate_probabilities([[1.0, 0.0], [0.5, 0.5]], [1, 0])
    assert metrics.example_count == 2
    assert metrics.zero_probability_examples == 1
    assert metrics.cross_entropy is None
    assert metrics.perplexity is None
    assert metrics.accuracy == pytest.approx(0.5)
    assert "1 of 2" in metrics.reason


def test_unseen_transition_without_smoothing_is_undefined_but_not_dropped() -> None:
    metrics = evaluate_probabilities([[0.0, 0.0, 0.0]], [1])
    assert metrics.example_count == 1
    assert metrics.zero_probability_examples == 1
    assert metrics.cross_entropy is None
    assert metrics.accuracy is None
    assert "zero probability" in metrics.reason


def test_logits_evaluation_uses_stable_softmax_and_accuracy() -> None:
    logits = torch.tensor([[1000.0, 0.0], [0.0, 1000.0]])
    metrics = evaluate_logits(logits, torch.tensor([0, 1]))
    assert metrics.cross_entropy is not None
    assert math.isfinite(metrics.cross_entropy)
    assert metrics.accuracy == 1.0


def test_numerical_stability_for_tiny_probability_and_large_perplexity() -> None:
    tiny = 1e-300
    metrics = evaluate_probabilities([[tiny, 1.0 - tiny]], [0])
    assert metrics.cross_entropy == pytest.approx(-math.log(tiny))
    assert math.isfinite(metrics.cross_entropy)
    assert perplexity_from_cross_entropy(1000.0) == math.inf


def test_invalid_probabilities_and_shapes_are_rejected() -> None:
    with pytest.raises(ValueError, match="Probabilities"):
        evaluate_probabilities([[1.1, -0.1]], [0])
    with pytest.raises(ValueError, match="rectangular"):
        evaluate_probabilities([[0.5], [0.5, 0.5]], [0, 1])
    with pytest.raises(ValueError, match="one index per"):
        evaluate_probabilities([[0.5, 0.5]], [])
    with pytest.raises(ValueError, match="outside"):
        evaluate_probabilities([[0.5, 0.5]], [2])
    with pytest.raises(TypeError, match="integer"):
        evaluate_probabilities([[0.5, 0.5]], [0.0])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="Log probabilities"):
        evaluate_log_probabilities([[math.nan, 0.0]], [0])
