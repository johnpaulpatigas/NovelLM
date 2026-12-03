"""Reusable next-character metrics in natural-log units."""

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import torch
from torch import Tensor
from torch.nn import functional as F

NumericRows = Union[Sequence[Sequence[float]], Tensor]
TargetValues = Union[Sequence[int], Tensor]


@dataclass(frozen=True)
class NextCharacterMetrics:
    """Aggregate metrics for next-character predictions.

    Cross-entropy and mean negative log-likelihood are the same quantity under
    the natural-log convention. Both are retained so reports can name either
    without ambiguity. Numeric fields are ``None`` when the metric is undefined.
    """

    example_count: int
    total_negative_log_likelihood: Optional[float]
    mean_negative_log_likelihood: Optional[float]
    cross_entropy: Optional[float]
    perplexity: Optional[float]
    accuracy: Optional[float]
    zero_probability_examples: int
    reason: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly representation."""
        return asdict(self)


def perplexity_from_cross_entropy(cross_entropy: float) -> float:
    """Return ``exp(cross_entropy)`` using natural logarithms.

    A very large but finite cross-entropy can overflow the floating-point
    exponent. In that case infinity is returned rather than raising, because
    the limit is well defined and callers can report it explicitly.
    """
    if (
        not isinstance(cross_entropy, (int, float))
        or isinstance(cross_entropy, bool)
        or not math.isfinite(float(cross_entropy))
        or cross_entropy < 0
    ):
        raise ValueError("Cross-entropy must be a finite, non-negative number.")
    try:
        return math.exp(float(cross_entropy))
    except OverflowError:
        return math.inf


def _coerce_rows(values: NumericRows, name: str) -> List[List[float]]:
    if isinstance(values, Tensor):
        if values.ndim != 2:
            raise ValueError("{} must have shape [examples, outcomes].".format(name))
        return values.detach().to(device="cpu", dtype=torch.float64).tolist()
    try:
        rows = [list(row) for row in values]
    except TypeError as exc:
        raise TypeError("{} must be a two-dimensional sequence or tensor.".format(name)) from exc
    if not rows:
        return rows
    width = len(rows[0])
    if width < 1:
        raise ValueError("{} rows cannot be empty.".format(name))
    converted: List[List[float]] = []
    for row in rows:
        if len(row) != width:
            raise ValueError("{} must be rectangular.".format(name))
        try:
            converted.append([float(value) for value in row])
        except (TypeError, ValueError) as exc:
            raise TypeError("{} must contain numeric values.".format(name)) from exc
    return converted


def _coerce_targets(targets: TargetValues, example_count: int, width: int) -> List[int]:
    if isinstance(targets, Tensor):
        if targets.ndim != 1:
            raise ValueError("Targets must have shape [examples].")
        raw_targets: Iterable[Any] = targets.detach().to(device="cpu").tolist()
    else:
        try:
            raw_targets = list(targets)
        except TypeError as exc:
            raise TypeError("Targets must be a one-dimensional sequence or tensor.") from exc
    result: List[int] = []
    for target in raw_targets:
        if not isinstance(target, int) or isinstance(target, bool):
            raise TypeError("Targets must be integer outcome indices.")
        if target < 0 or target >= width:
            raise ValueError(
                "Target index {} is outside the outcome range [0, {}).".format(target, width)
            )
        result.append(target)
    if len(result) != example_count:
        raise ValueError("Targets must contain one index per probability row.")
    return result


def _metrics_from_log_probabilities(
    log_probabilities: List[List[float]],
    targets: List[int],
) -> NextCharacterMetrics:
    example_count = len(log_probabilities)
    if example_count == 0:
        return NextCharacterMetrics(
            example_count=0,
            total_negative_log_likelihood=None,
            mean_negative_log_likelihood=None,
            cross_entropy=None,
            perplexity=None,
            accuracy=None,
            zero_probability_examples=0,
            reason="No validation examples were evaluated.",
        )

    total_nll = 0.0
    zero_probability_examples = 0
    correct = 0
    accuracy_examples = 0

    for row, target in zip(log_probabilities, targets):
        finite_values = []
        for value in row:
            if math.isnan(value) or value == math.inf:
                raise ValueError(
                    "Log probabilities must be finite or negative infinity; got {}.".format(value)
                )
            if value != -math.inf:
                finite_values.append(value)

        if finite_values:
            best = max(finite_values)
            predicted = row.index(best)
            accuracy_examples += 1
            if predicted == target:
                correct += 1

        target_log_probability = row[target]
        if target_log_probability == -math.inf:
            zero_probability_examples += 1
        else:
            if target_log_probability > 1e-9:
                raise ValueError("Log probabilities must be non-positive.")
            total_nll -= target_log_probability

    accuracy = correct / accuracy_examples if accuracy_examples else None
    if zero_probability_examples:
        return NextCharacterMetrics(
            example_count=example_count,
            total_negative_log_likelihood=None,
            mean_negative_log_likelihood=None,
            cross_entropy=None,
            perplexity=None,
            accuracy=accuracy,
            zero_probability_examples=zero_probability_examples,
            reason=(
                "Cross-entropy and perplexity are undefined because {} of {} validation "
                "examples have zero probability under the model. Those examples were not "
                "discarded, and accuracy is still reported when a prediction is defined."
            ).format(zero_probability_examples, example_count),
        )

    mean_nll = total_nll / example_count
    return NextCharacterMetrics(
        example_count=example_count,
        total_negative_log_likelihood=total_nll,
        mean_negative_log_likelihood=mean_nll,
        cross_entropy=mean_nll,
        perplexity=perplexity_from_cross_entropy(mean_nll),
        accuracy=accuracy,
        zero_probability_examples=0,
        reason=None,
    )


def evaluate_log_probabilities(
    log_probabilities: NumericRows,
    targets: TargetValues,
) -> NextCharacterMetrics:
    """Evaluate log-probability rows without silently dropping examples."""
    rows = _coerce_rows(log_probabilities, "Log probabilities")
    width = len(rows[0]) if rows else 0
    checked_targets = _coerce_targets(targets, len(rows), width) if rows else []
    if not rows:
        if isinstance(targets, Tensor):
            if targets.ndim != 1:
                raise ValueError("Targets must have shape [examples].")
            target_count = targets.numel()
        else:
            try:
                target_count = len(list(targets))
            except TypeError as exc:
                raise TypeError(
                    "Targets must be a one-dimensional sequence or tensor."
                ) from exc
        if target_count:
            raise ValueError("Targets must be empty when there are no probability rows.")
        return _metrics_from_log_probabilities([], [])
    return _metrics_from_log_probabilities(rows, checked_targets)


def evaluate_probabilities(
    probabilities: NumericRows,
    targets: TargetValues,
) -> NextCharacterMetrics:
    """Evaluate next-character probabilities using natural-log cross-entropy."""
    rows = _coerce_rows(probabilities, "Probabilities")
    if not rows:
        return evaluate_log_probabilities([], targets)
    log_rows: List[List[float]] = []
    for row in rows:
        log_row: List[float] = []
        for probability in row:
            if not math.isfinite(probability) or probability < 0.0 or probability > 1.0 + 1e-9:
                raise ValueError("Probabilities must be finite and in [0, 1].")
            log_row.append(math.log(probability) if probability > 0.0 else -math.inf)
        log_rows.append(log_row)
    return evaluate_log_probabilities(log_rows, targets)


def evaluate_logits(logits: Tensor, targets: TargetValues) -> NextCharacterMetrics:
    """Evaluate raw next-character logits with a numerically stable softmax."""
    if not isinstance(logits, Tensor):
        raise TypeError("Logits must be a PyTorch tensor.")
    if logits.ndim != 2 or logits.shape[1] < 1:
        raise ValueError("Logits must have shape [examples, outcomes].")
    if logits.numel() == 0:
        return evaluate_log_probabilities(torch.empty((0, logits.shape[1])), targets)
    if logits.shape[0] != (
        int(targets.numel()) if isinstance(targets, Tensor) else len(targets)
    ):
        raise ValueError("Logits and targets must contain the same number of examples.")
    log_probabilities = F.log_softmax(
        logits.detach().to(device="cpu", dtype=torch.float64), dim=-1
    )
    return evaluate_log_probabilities(log_probabilities, targets)


def top1_accuracy(probabilities: NumericRows, targets: TargetValues) -> float:
    """Return top-1 accuracy for probability rows."""
    metrics = evaluate_probabilities(probabilities, targets)
    if metrics.accuracy is None:
        raise ValueError("Top-1 accuracy is undefined without evaluable examples.")
    return metrics.accuracy
