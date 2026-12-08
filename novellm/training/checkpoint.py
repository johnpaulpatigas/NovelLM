"""Atomic Transformer checkpoints and dataset/tokenizer identity checks.

Checkpoints are self-describing, CPU-portable dictionaries.  Model parameters,
optimizer state, scheduler state, progress, and random-number-generator state
are all stored so a run can resume from the exact point it was saved.  Dataset
and tokenizer identities are stored as hashes rather than novel text.

The format is deliberately strict: loading rejects unknown versions, missing
fields, malformed progress, incompatible model shapes, and dataset/tokenizer
mismatches with actionable errors.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import struct
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import torch
from torch import Tensor

from novellm.dataset import PreparedDataset
from novellm.model import TransformerConfig
from novellm.training.transformer_config import TransformerTrainingConfig

CHECKPOINT_FORMAT = "novellm-transformer-checkpoint"
CHECKPOINT_FORMAT_VERSION = 1

_REQUIRED_FIELDS = {
    "format",
    "format_version",
    "created_at_utc",
    "model_config",
    "training_config",
    "model_state",
    "optimizer_state",
    "scheduler_state",
    "progress",
    "history",
    "rng_state",
    "dataset_identity",
    "tokenizer_identity",
    "environment",
}

_SCHEDULE_KEYS = (
    "epochs",
    "batch_size",
    "learning_rate",
    "weight_decay",
    "adam_beta1",
    "adam_beta2",
    "adam_epsilon",
    "gradient_clip_norm",
    "gradient_accumulation_steps",
    "warmup_steps",
    "lr_decay",
    "min_lr_ratio",
    "seed",
)

_TOKENIZER_IDENTITY_KEYS = (
    "identifier",
    "sha256",
    "integrity_digest",
    "format",
    "format_version",
    "algorithm_version",
    "vocab_size",
    "base_vocabulary_size",
    "special_tokens",
    "learned_merges",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _require_int(name: str, value: Any, *, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError("{} must be an integer >= {}.".format(name, minimum))
    return value


def _require_finite(name: str, value: Any) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError("{} must be a finite number.".format(name))
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("{} must be a finite number.".format(name))
    return number


def dataset_fingerprint(dataset: PreparedDataset) -> str:
    """Return a deterministic SHA-256 over tokenizer identity and token splits."""
    if not isinstance(dataset, PreparedDataset):
        raise TypeError("dataset must be a PreparedDataset.")
    digest = hashlib.sha256()
    digest.update(b"novellm-transformer-dataset-v1\x00")
    digest.update(dataset.tokenizer.sha256.encode("utf-8"))
    digest.update(str(dataset.config.context_length).encode("ascii"))
    digest.update(str(dataset.pad_token_id).encode("ascii"))
    digest.update(dataset.config.packing_scope.encode("ascii"))
    digest.update(b"\x00")
    for split in (dataset.train, dataset.validation):
        digest.update(split.name.encode("ascii"))
        digest.update(len(split.sequences).to_bytes(8, byteorder="big"))
        for sequence in split.sequences:
            digest.update(int(sequence.sequence_id).to_bytes(8, byteorder="big"))
            tokens = sequence.tokens
            digest.update(len(tokens).to_bytes(8, byteorder="big"))
            try:
                digest.update(struct.pack(">{}I".format(len(tokens)), *tokens))
            except struct.error as exc:
                raise ValueError(
                    "Dataset token IDs must fit in an unsigned 32-bit integer."
                ) from exc
    return digest.hexdigest()


def dataset_identity(dataset: PreparedDataset) -> Dict[str, Any]:
    """Return checkpoint-safe dataset provenance metadata without novel text."""
    if not isinstance(dataset, PreparedDataset):
        raise TypeError("dataset must be a PreparedDataset.")
    manifest: Mapping[str, Any] = dataset.manifest or {}
    return {
        "fingerprint": dataset_fingerprint(dataset),
        "dataset_id": manifest.get("dataset_id"),
        "format": manifest.get("format"),
        "format_version": manifest.get("format_version"),
        "tokenizer_sha256": dataset.tokenizer.sha256,
        "tokenizer_identifier": dataset.tokenizer.identifier,
        "context_length": dataset.config.context_length,
        "pad_token_id": dataset.pad_token_id,
        "train_sequences": dataset.train.sequence_count,
        "validation_sequences": dataset.validation.sequence_count,
        "train_tokens": dataset.train.token_count,
        "validation_tokens": dataset.validation.token_count,
    }


def tokenizer_identity(dataset: PreparedDataset) -> Dict[str, Any]:
    """Return the self-contained tokenizer reference from a dataset."""
    if not isinstance(dataset, PreparedDataset):
        raise TypeError("dataset must be a PreparedDataset.")
    return dataset.tokenizer.to_dict()


def _tokenizer_identity_matches(
    saved: Mapping[str, Any], current: Mapping[str, Any]
) -> bool:
    if not isinstance(saved, Mapping):
        return False
    for key in _TOKENIZER_IDENTITY_KEYS:
        if saved.get(key) != current.get(key):
            return False
    return True


_BYTE_ALGORITHM_VERSION = "novellm-byte-v1"


def tokenizer_identity_from_artifact(
    tokenizer_path: Union[str, Path],
    *,
    tokenizer: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build checkpoint-compatible tokenizer identity from a serialized artifact."""
    from novellm.corpus.io import read_json, sha256_file
    from novellm.tokenizer import BPETokenizer, ByteTokenizer, load_tokenizer

    source = Path(tokenizer_path)
    if tokenizer is None:
        tokenizer = load_tokenizer(source)
    payload = read_json(source)
    if not isinstance(payload, Mapping):
        raise ValueError(
            "Tokenizer artifact at {!r} must be a JSON object.".format(source)
        )
    integrity = payload.get("integrity")
    if not isinstance(integrity, Mapping):
        raise ValueError(
            "Tokenizer artifact at {!r} is missing an integrity object.".format(source)
        )
    integrity_digest = integrity.get("digest")
    if not isinstance(integrity_digest, str) or not integrity_digest:
        raise ValueError(
            "Tokenizer artifact at {!r} has an invalid integrity digest.".format(source)
        )

    if isinstance(tokenizer, BPETokenizer):
        training_config = tokenizer.training_config or {}
        algorithm_version = training_config.get("algorithm_version")
        if not isinstance(algorithm_version, str) or not algorithm_version:
            raise ValueError(
                "BPE tokenizer at {!r} does not record algorithm_version in "
                "training_config.".format(source)
            )
        learned_merges = len(tokenizer.merges)
    elif isinstance(tokenizer, ByteTokenizer):
        algorithm_version = _BYTE_ALGORITHM_VERSION
        learned_merges = 0
    else:
        raise TypeError(
            "tokenizer must be a ByteTokenizer or BPETokenizer; got {!r}.".format(
                type(tokenizer).__name__
            )
        )

    return {
        "path": str(source.resolve()),
        "identifier": source.stem,
        "sha256": sha256_file(source),
        "integrity_digest": integrity_digest,
        "format": str(payload.get("format")),
        "format_version": int(payload.get("format_version")),
        "algorithm_version": algorithm_version,
        "vocab_size": tokenizer.vocab_size,
        "base_vocabulary_size": tokenizer.base_vocabulary_size,
        "special_tokens": [
            {"token": special.token, "id": special.id}
            for special in tokenizer.special_tokens.tokens
        ],
        "learned_merges": learned_merges,
    }


def validate_generation_tokenizer_identity(
    saved: Mapping[str, Any],
    current: Mapping[str, Any],
) -> None:
    """Reject a loaded tokenizer whose identity does not match the checkpoint."""
    if not isinstance(saved, Mapping):
        raise ValueError("Checkpoint tokenizer_identity must be an object.")
    keys_to_check = tuple(
        key for key in _TOKENIZER_IDENTITY_KEYS if key in saved
    )
    if not keys_to_check:
        vocab = saved.get("vocab_size")
        if vocab is not None:
            keys_to_check = ("vocab_size",)

    mismatches: list[str] = []
    for key in keys_to_check:
        saved_value = saved.get(key)
        current_value = current.get(key)
        if saved_value != current_value:
            mismatches.append(
                "{}: checkpoint has {!r}, tokenizer has {!r}.".format(
                    key, saved_value, current_value
                )
            )
    if mismatches:
        raise ValueError(
            "Tokenizer does not match the checkpoint tokenizer_identity: "
            + " ".join(mismatches)
        )


def _validate_model_config(payload: Any) -> None:
    if not isinstance(payload, Mapping):
        raise ValueError("Checkpoint model configuration must be an object.")
    try:
        TransformerConfig(**dict(payload))
    except (TypeError, ValueError) as exc:
        raise ValueError("Checkpoint model configuration is invalid.") from exc


def _validate_training_config(payload: Any) -> None:
    if not isinstance(payload, Mapping):
        raise ValueError("Checkpoint training configuration must be an object.")
    try:
        TransformerTrainingConfig.from_dict(dict(payload))
    except (TypeError, ValueError) as exc:
        raise ValueError("Checkpoint training configuration is invalid.") from exc


def _validate_progress(progress: Any) -> None:
    if not isinstance(progress, Mapping):
        raise ValueError("Checkpoint progress must be an object.")
    required = (
        "epoch",
        "batches_in_epoch",
        "optimizer_updates",
        "micro_batches_seen",
        "tokens_seen",
        "epoch_train_loss_sum",
        "epoch_train_tokens",
        "epoch_duration_seconds",
        "best_validation_loss",
    )
    missing = [key for key in required if key not in progress]
    if missing:
        raise ValueError(
            "Checkpoint progress is missing fields: {}.".format(sorted(missing))
        )
    _require_int("progress.epoch", progress["epoch"])
    _require_int("progress.batches_in_epoch", progress["batches_in_epoch"])
    _require_int("progress.optimizer_updates", progress["optimizer_updates"])
    _require_int("progress.micro_batches_seen", progress["micro_batches_seen"])
    _require_int("progress.tokens_seen", progress["tokens_seen"])
    _require_int("progress.epoch_train_tokens", progress["epoch_train_tokens"])
    loss_sum = _require_finite(
        "progress.epoch_train_loss_sum", progress["epoch_train_loss_sum"]
    )
    if loss_sum < 0.0:
        raise ValueError("progress.epoch_train_loss_sum must be non-negative.")
    duration = _require_finite(
        "progress.epoch_duration_seconds", progress["epoch_duration_seconds"]
    )
    if duration < 0.0:
        raise ValueError("progress.epoch_duration_seconds must be non-negative.")
    best = progress["best_validation_loss"]
    if best is not None:
        best = _require_finite("progress.best_validation_loss", best)
        if best < 0.0:
            raise ValueError("progress.best_validation_loss must be non-negative.")


def _validate_tensor_dict(name: str, value: Any) -> None:
    if not isinstance(value, Mapping):
        raise ValueError("{} must be an object of tensors.".format(name))
    if not value:
        raise ValueError("{} must not be empty.".format(name))
    for key, tensor in value.items():
        if not isinstance(key, str) or not key:
            raise ValueError("{} keys must be non-empty strings.".format(name))
        if not isinstance(tensor, Tensor):
            raise ValueError(
                "{}[{!r}] must be a torch.Tensor.".format(name, key)
            )


def _validate_payload(payload: Any) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint payload must be a dictionary.")
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(
            "Checkpoint format is {!r}; expected {!r}.".format(
                payload.get("format"), CHECKPOINT_FORMAT
            )
        )
    if payload.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            "Checkpoint format version is {!r}; expected {}.".format(
                payload.get("format_version"), CHECKPOINT_FORMAT_VERSION
            )
        )
    missing = sorted(_REQUIRED_FIELDS.difference(payload))
    if missing:
        raise ValueError(
            "Checkpoint is missing required fields: {}.".format(missing)
        )
    if not isinstance(payload["created_at_utc"], str) or not payload["created_at_utc"]:
        raise ValueError("Checkpoint creation time is malformed.")
    _validate_model_config(payload["model_config"])
    _validate_training_config(payload["training_config"])
    _validate_tensor_dict("model_state", payload["model_state"])
    if not isinstance(payload["optimizer_state"], Mapping):
        raise ValueError("Checkpoint optimizer state must be an object.")
    if not isinstance(payload["scheduler_state"], Mapping):
        raise ValueError("Checkpoint scheduler state must be an object.")
    _validate_progress(payload["progress"])
    history = payload["history"]
    if not isinstance(history, list) or any(
        not isinstance(item, Mapping) for item in history
    ):
        raise ValueError("Checkpoint epoch history must be a list of objects.")
    if not isinstance(payload["rng_state"], Mapping):
        raise ValueError("Checkpoint RNG state must be an object.")
    if not isinstance(payload["dataset_identity"], Mapping):
        raise ValueError("Checkpoint dataset identity must be an object.")
    if not isinstance(payload["tokenizer_identity"], Mapping):
        raise ValueError("Checkpoint tokenizer identity must be an object.")
    if not isinstance(payload["environment"], Mapping):
        raise ValueError("Checkpoint environment metadata must be an object.")
    return payload


def read_transformer_checkpoint(path: Union[str, Path]) -> Dict[str, Any]:
    """Read and strictly validate a local Transformer checkpoint."""
    source = Path(path)
    try:
        payload = torch.load(str(source), map_location="cpu", weights_only=True)
    except Exception as exc:  # PyTorch raises several incompatible exception types.
        raise ValueError(
            "Could not read a valid Transformer checkpoint at {!r}.".format(
                str(source)
            )
        ) from exc
    return _validate_payload(payload)


def save_transformer_checkpoint(
    path: Union[str, Path], payload: Dict[str, Any]
) -> str:
    """Validate and atomically write a Transformer checkpoint."""
    destination = Path(path)
    _validate_payload(payload)
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".tmp", dir=str(destination.parent)
    )
    os.close(handle)
    try:
        torch.save(payload, temporary_name)
        os.replace(temporary_name, destination)
    except Exception:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise
    return str(destination)


def assert_checkpoint_compatible(
    payload: Mapping[str, Any],
    *,
    model_config: TransformerConfig,
    dataset: PreparedDataset,
    training_config: TransformerTrainingConfig,
) -> None:
    """Reject a checkpoint that does not belong to this model, data, and run."""
    if not isinstance(model_config, TransformerConfig):
        raise TypeError("model_config must be a TransformerConfig.")
    if not isinstance(dataset, PreparedDataset):
        raise TypeError("dataset must be a PreparedDataset.")
    if not isinstance(training_config, TransformerTrainingConfig):
        raise TypeError("training_config must be a TransformerTrainingConfig.")

    saved_model = payload["model_config"]
    if dict(saved_model) != model_config.to_dict():
        raise ValueError(
            "Checkpoint model architecture does not match the current model."
        )

    saved_dataset = payload["dataset_identity"]
    if saved_dataset.get("fingerprint") != dataset_fingerprint(dataset):
        raise ValueError(
            "Checkpoint dataset tokens or splits do not match the prepared dataset."
        )
    if not _tokenizer_identity_matches(
        payload["tokenizer_identity"], tokenizer_identity(dataset)
    ):
        raise ValueError(
            "Checkpoint tokenizer identity does not match the prepared dataset tokenizer."
        )

    saved_config = TransformerTrainingConfig.from_dict(
        dict(payload["training_config"])
    )
    current = training_config.to_dict()
    for key in _SCHEDULE_KEYS:
        saved_value = getattr(saved_config, key)
        current_value = current.get(key)
        if saved_value == current_value:
            continue
        if key == "epochs":
            if not isinstance(current_value, int) or current_value < saved_value:
                raise ValueError(
                    "Cannot resume with fewer epochs ({}) than the checkpoint "
                    "({}).".format(current_value, saved_value)
                )
            continue
        if key in ("batch_size", "gradient_accumulation_steps"):
            progress = payload.get("progress")
            batches_in_epoch = (
                int(progress["batches_in_epoch"])
                if isinstance(progress, Mapping)
                else None
            )
            if batches_in_epoch == 0:
                continue
            raise ValueError(
                "Cannot change {!r} mid-epoch; resume from a checkpoint with "
                "batches_in_epoch == 0.".format(key)
            )
        raise ValueError(
            "Checkpoint training setting {!r} does not match the current "
            "configuration.".format(key)
        )


def checkpoint_metadata_summary(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Return human-readable metadata without model tensors or novel text."""
    tokenizer = payload["tokenizer_identity"]
    environment = dict(payload["environment"])
    environment["current_python_version"] = platform.python_version()
    environment["current_torch_version"] = torch.__version__
    return {
        "format": payload["format"],
        "format_version": payload["format_version"],
        "created_at_utc": payload["created_at_utc"],
        "model_config": dict(payload["model_config"]),
        "training_config": dict(payload["training_config"]),
        "progress": dict(payload["progress"]),
        "history": [dict(item) for item in payload["history"]],
        "scheduler_state": dict(payload["scheduler_state"]),
        "dataset_identity": dict(payload["dataset_identity"]),
        "tokenizer_identity": {
            key: tokenizer.get(key) for key in _TOKENIZER_IDENTITY_KEYS
        },
        "environment": environment,
    }


def metadata_json(payload: Mapping[str, Any]) -> str:
    """Serialize checkpoint metadata deterministically as JSON."""
    return json.dumps(
        checkpoint_metadata_summary(payload),
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )
