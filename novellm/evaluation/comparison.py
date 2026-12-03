"""Deterministic evaluation and comparison of the two bigram baselines."""

import hashlib
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from novellm.data.splits import CharacterDataSplit, prepare_character_data
from novellm.evaluation.metrics import (
    NextCharacterMetrics,
    evaluate_logits,
    evaluate_probabilities,
)
from novellm.generation.neural_bigram import generate_neural_text
from novellm.models.bigram import StatisticalBigramModel
from novellm.models.neural_bigram import NeuralBigramModel
from novellm.training.config import TrainingConfig
from novellm.training.engine import build_neural_bigram_engine
from scripts.environment import environment_info

REPORT_SCHEMA_VERSION = 1
EVALUATION_METRIC_UNITS = "natural logarithms over next-character examples"


@dataclass(frozen=True)
class StatisticalBigramEvaluation:
    """Fitted statistical model and its held-out measurements."""

    model: StatisticalBigramModel
    metrics: NextCharacterMetrics
    training_seconds: float
    evaluation_seconds: float
    parameter_count: int
    parameter_definition: str
    observed_transitions: int


@dataclass(frozen=True)
class NeuralBigramEvaluation:
    """Loaded neural model and its held-out measurements."""

    model: NeuralBigramModel
    metrics: NextCharacterMetrics
    training_seconds: Optional[float]
    evaluation_seconds: float
    parameter_count: int
    checkpoint_path: str
    trained_from_scratch: bool
    device: str


def _hash_documents(documents: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for document in documents:
        encoded = document.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, byteorder="big"))
        digest.update(encoded)
    return digest.hexdigest()


def _hash_file(path: Optional[Path]) -> Optional[str]:
    if path is None:
        return None
    try:
        return hashlib.sha256(path.expanduser().read_bytes()).hexdigest()
    except OSError:
        return None


def _hash_pairs(inputs: Tensor, targets: Tensor) -> str:
    digest = hashlib.sha256()
    for input_id, target_id in zip(inputs.tolist(), targets.tolist()):
        digest.update(int(input_id).to_bytes(8, byteorder="big", signed=True))
        digest.update(int(target_id).to_bytes(8, byteorder="big", signed=True))
    return digest.hexdigest()


def dataset_statistics(data: CharacterDataSplit) -> Dict[str, Any]:
    """Return the shared dataset counts used by both evaluations."""
    training_characters = sum(len(document) for document in data.train_documents)
    validation_characters = sum(len(document) for document in data.validation_documents)
    return {
        "training_documents": len(data.train_documents),
        "validation_documents": len(data.validation_documents),
        "training_characters": training_characters,
        "validation_characters": validation_characters,
        "training_pairs": int(data.train_inputs.numel()),
        "validation_pairs": int(data.validation_inputs.numel()),
        "vocabulary_size": data.vocabulary.size,
        "training_pair_sha256": _hash_pairs(data.train_inputs, data.train_targets),
        "validation_pair_sha256": _hash_pairs(
            data.validation_inputs, data.validation_targets
        ),
    }


def _vocabulary_metadata(data: CharacterDataSplit) -> Dict[str, Any]:
    characters = list(data.vocabulary.characters)
    return {
        "size": data.vocabulary.size,
        "characters": characters,
        "sha256": hashlib.sha256("".join(characters).encode("utf-8")).hexdigest(),
    }


def _probability_rows_for_validation(
    model: StatisticalBigramModel,
    data: CharacterDataSplit,
) -> List[Tuple[float, ...]]:
    rows = []
    for input_id in data.validation_inputs.tolist():
        rows.append(model.transition_probabilities[input_id])
    return rows


def evaluate_statistical_bigram(
    data: CharacterDataSplit,
    smoothing: float,
) -> StatisticalBigramEvaluation:
    """Fit on training documents only and evaluate shared validation pairs."""
    training_started = time.perf_counter()
    model = StatisticalBigramModel(smoothing=smoothing).fit(
        data.train_documents, vocabulary=data.vocabulary
    )
    training_seconds = time.perf_counter() - training_started

    evaluation_started = time.perf_counter()
    metrics = evaluate_probabilities(
        _probability_rows_for_validation(model, data),
        data.validation_targets.tolist(),
    )
    evaluation_seconds = time.perf_counter() - evaluation_started

    parameter_count = data.vocabulary.size ** 2
    return StatisticalBigramEvaluation(
        model=model,
        metrics=metrics,
        training_seconds=training_seconds,
        evaluation_seconds=evaluation_seconds,
        parameter_count=parameter_count,
        parameter_definition=(
            "one conditional-probability cell per input and next-character pair "
            "(vocabulary size squared); most cells are unobserved and zero without smoothing"
        ),
        observed_transitions=model.total_transitions,
    )


def _batches(total: int, batch_size: int):
    for start in range(0, total, batch_size):
        yield start, min(start + batch_size, total)


def evaluate_neural_model(
    model: NeuralBigramModel,
    inputs: Tensor,
    targets: Tensor,
    batch_size: int,
    device: torch.device,
) -> NextCharacterMetrics:
    """Evaluate all supplied pairs without gradients or parameter updates."""
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("Evaluation batch size must be a positive integer.")
    if inputs.ndim != 1 or targets.ndim != 1 or inputs.numel() != targets.numel():
        raise ValueError("Evaluation inputs and targets must be one-dimensional and equal length.")
    if inputs.numel() == 0:
        raise ValueError("Evaluation requires at least one validation pair.")
    if (
        int(inputs.min().item()) < 0
        or int(inputs.max().item()) >= model.vocab_size
        or int(targets.min().item()) < 0
        or int(targets.max().item()) >= model.vocab_size
    ):
        raise ValueError("Validation IDs exceed the neural model vocabulary range.")

    was_training = model.training
    model.eval()
    logits: List[Tensor] = []
    try:
        with torch.no_grad():
            for start, end in _batches(inputs.numel(), batch_size):
                batch_inputs = inputs[start:end].to(device)
                batch_logits = model(batch_inputs)
                logits.append(batch_logits.detach().to(device="cpu"))
    finally:
        model.train(was_training)
    return evaluate_logits(torch.cat(logits, dim=0), targets)


def _load_or_train_neural(
    data: CharacterDataSplit,
    config: TrainingConfig,
    checkpoint_path: Optional[Path],
) -> NeuralBigramEvaluation:
    trained_from_scratch = checkpoint_path is None
    training_seconds: Optional[float] = None

    if checkpoint_path is None:
        training_engine = build_neural_bigram_engine(data, config)
        training_started = time.perf_counter()
        training_engine.train()
        training_seconds = time.perf_counter() - training_started
        checkpoint_path = Path(training_engine.save_checkpoint())
    else:
        checkpoint_path = Path(checkpoint_path)

    loaded_engine = build_neural_bigram_engine(data, config)
    loaded_engine.load_checkpoint(str(checkpoint_path))
    selected_device = loaded_engine.device

    evaluation_started = time.perf_counter()
    metrics = evaluate_neural_model(
        loaded_engine.model,
        data.validation_inputs,
        data.validation_targets,
        config.batch_size,
        selected_device,
    )
    evaluation_seconds = time.perf_counter() - evaluation_started

    return NeuralBigramEvaluation(
        model=loaded_engine.model,
        metrics=metrics,
        training_seconds=training_seconds,
        evaluation_seconds=evaluation_seconds,
        parameter_count=sum(
            parameter.numel() for parameter in loaded_engine.model.parameters()
        ),
        checkpoint_path=str(checkpoint_path),
        trained_from_scratch=trained_from_scratch,
        device=str(selected_device),
    )


def generation_comparison(
    statistical: StatisticalBigramEvaluation,
    neural: NeuralBigramEvaluation,
    vocabulary_size: int,
    start_character: str,
    length: int,
    seed: int,
    temperature: float,
) -> Dict[str, Any]:
    """Generate deterministic samples from both models with one configuration."""
    if neural.model.vocab_size != vocabulary_size:
        raise ValueError("Neural model vocabulary size does not match the evaluation dataset.")
    statistical_text = statistical.model.generate(
        start_character=start_character,
        length=length,
        seed=seed,
        temperature=temperature,
    )
    neural_text = generate_neural_text(
        neural.model,
        statistical.model.vocabulary,
        start_character=start_character,
        length=length,
        temperature=temperature,
        seed=seed,
    )
    return {
        "configuration": {
            "start_character": start_character,
            "requested_length": length,
            "seed": seed,
            "temperature": temperature,
        },
        "statistical_bigram": {
            "text": statistical_text,
            "actual_length": len(statistical_text),
            "stopped_early": len(statistical_text) < length,
        },
        "neural_bigram": {
            "text": neural_text,
            "actual_length": len(neural_text),
            "stopped_early": len(neural_text) < length,
        },
    }


def _evaluation_id(identity: Dict[str, Any]) -> str:
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"), default=str)
    return "eval-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _model_configuration(model: NeuralBigramModel) -> Dict[str, Any]:
    return {
        "type": "NeuralBigramModel",
        "vocab_size": model.vocab_size,
        "embedding_dim": model.embedding_dim,
        "output_projection": "linear",
        "loss": "cross-entropy",
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
    }


def run_bigram_comparison(
    documents: Sequence[str],
    config: TrainingConfig,
    *,
    smoothing: float = 0.1,
    dataset_path: Optional[Path] = None,
    checkpoint_path: Optional[Path] = None,
    generation_start: str = "T",
    generation_length: int = 200,
    generation_seed: int = 42,
    generation_temperature: float = 1.0,
) -> Dict[str, Any]:
    """Run both baselines on one split and return a machine-readable report."""
    overall_started = time.perf_counter()
    data = prepare_character_data(
        documents,
        validation_fraction=config.validation_fraction,
        seed=config.seed,
    )
    dataset_path = None if dataset_path is None else Path(dataset_path)
    document_hash = _hash_documents(tuple(data.train_documents) + tuple(data.validation_documents))
    statistics = dataset_statistics(data)
    vocabulary = _vocabulary_metadata(data)

    statistical = evaluate_statistical_bigram(data, smoothing)
    neural = _load_or_train_neural(data, config, checkpoint_path)

    generation = generation_comparison(
        statistical,
        neural,
        data.vocabulary.size,
        generation_start,
        generation_length,
        generation_seed,
        generation_temperature,
    )

    total_seconds = time.perf_counter() - overall_started
    identity = {
        "dataset_sha256": document_hash,
        "vocabulary_sha256": vocabulary["sha256"],
        "statistics": statistics,
        "split": {
            "strategy": "document-first; no pair crosses document or split boundaries",
            "validation_fraction": config.validation_fraction,
            "seed": config.seed,
        },
        "statistical_model": {
            "smoothing": statistical.model.smoothing,
            "parameter_count": statistical.parameter_count,
        },
        "neural_model": _model_configuration(neural.model),
        "training_config": {
            key: value
            for key, value in config.to_dict().items()
            if key not in ("checkpoint_dir", "checkpoint_interval")
        },
        "generation_configuration": generation["configuration"],
    }
    report: Dict[str, Any] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "evaluation_id": _evaluation_id(identity),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "path": None if dataset_path is None else str(dataset_path),
            "source_sha256": _hash_file(dataset_path),
            "document_sha256": document_hash,
            "statistics": statistics,
            "vocabulary": vocabulary,
        },
        "split": identity["split"],
        "random_seed": config.seed,
        "statistical_model": {
            "type": "StatisticalBigramModel",
            "smoothing": statistical.model.smoothing,
            "parameter_count": statistical.parameter_count,
            "parameter_count_definition": statistical.parameter_definition,
            "observed_transitions": statistical.observed_transitions,
        },
        "neural_model": {
            **_model_configuration(neural.model),
            "checkpoint": neural.checkpoint_path,
            "trained_from_scratch": neural.trained_from_scratch,
        },
        "training_configuration": {
            **config.to_dict(),
            "optimizer": "AdamW",
            "loss": "cross-entropy",
            "device": neural.device,
        },
        "evaluation_metric_units": EVALUATION_METRIC_UNITS,
        "evaluation_protocol": {
            "statistical": "all validation pairs, fixed dataset order",
            "neural": "all validation pairs, fixed dataset order, no gradients",
            "note": "training-time evaluation_batch_count does not limit final comparison metrics",
        },
        "metrics": {
            "statistical_bigram": statistical.metrics.to_dict(),
            "neural_bigram": neural.metrics.to_dict(),
        },
        "generation": generation,
        "runtime_seconds": {
            "statistical_training": statistical.training_seconds,
            "statistical_evaluation": statistical.evaluation_seconds,
            "neural_training": neural.training_seconds,
            "neural_evaluation": neural.evaluation_seconds,
            "total": total_seconds,
        },
        "hardware": {
            **environment_info(),
            "selected_device": neural.device,
        },
        "limitations": [
            "The bundled synthetic corpus is a pipeline test dataset, not a literary benchmark.",
            "Both models use one character of context and cannot maintain long-range narrative state.",
            "Validation loss and top-1 next-character accuracy do not measure story quality.",
            "The statistical parameter count is the full transition table size and is not directly "
            "comparable to neural parameter counts.",
            "A single small split has high variance; differences may not generalize.",
            "Neural training time depends on hardware and backend kernels, so timings are indicative.",
        ],
    }
    return report


def write_evaluation_report(report: Dict[str, Any], path: Path) -> str:
    """Write one report atomically as strict, reproducible JSON."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    temporary_path = destination.with_name(destination.name + ".tmp")
    temporary_path.write_text(serialized + "\n", encoding="utf-8")
    temporary_path.replace(destination)
    return str(destination)


def summarize_report(report: Dict[str, Any]) -> str:
    """Format a short human-readable summary of a comparison report."""
    statistical = report["metrics"]["statistical_bigram"]
    neural = report["metrics"]["neural_bigram"]

    def value(metrics: Dict[str, Any], key: str) -> str:
        item = metrics.get(key)
        if item is None:
            return "undefined"
        if isinstance(item, float) and not math.isfinite(item):
            return str(item)
        return "{:.6f}".format(item)

    return "\n".join(
        (
            "Evaluation ID: {}".format(report["evaluation_id"]),
            "Dataset: {} training pairs, {} validation pairs, vocabulary {}".format(
                report["dataset"]["statistics"]["training_pairs"],
                report["dataset"]["statistics"]["validation_pairs"],
                report["dataset"]["statistics"]["vocabulary_size"],
            ),
            "Statistical bigram: cross-entropy {}, perplexity {}, accuracy {}".format(
                value(statistical, "cross_entropy"),
                value(statistical, "perplexity"),
                value(statistical, "accuracy"),
            ),
            "Neural bigram: cross-entropy {}, perplexity {}, accuracy {}".format(
                value(neural, "cross_entropy"),
                value(neural, "perplexity"),
                value(neural, "accuracy"),
            ),
        )
    )
