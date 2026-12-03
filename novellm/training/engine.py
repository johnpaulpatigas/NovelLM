"""Reusable mini-batch training and validation for the neural bigram."""

import hashlib
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch import Tensor

from novellm.data.splits import CharacterDataSplit
from novellm.data.vocabulary import CharacterVocabulary
from novellm.models.neural_bigram import NeuralBigramModel, next_character_loss
from novellm.training.batching import StatefulBatchSampler
from novellm.training.config import TrainingConfig
from scripts.environment import select_device


def seed_everything(seed: int) -> None:
    """Seed Python, CPU PyTorch, and MPS PyTorch RNGs when available."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available() and hasattr(torch, "mps"):
        torch.mps.manual_seed(seed)


def build_neural_bigram_engine(
    data: CharacterDataSplit,
    config: TrainingConfig,
) -> "TrainingEngine":
    """Seed initialization, construct the fixed architecture, and make an engine."""
    seed_everything(config.seed)
    model = NeuralBigramModel(data.vocabulary.size)
    return TrainingEngine(model, data, config)


def _dataset_fingerprint(data: CharacterDataSplit) -> str:
    """Hash source documents with split labels and lengths to bind resume data."""
    digest = hashlib.sha256()
    for label, documents in (
        (b"train", data.train_documents),
        (b"validation", data.validation_documents),
    ):
        digest.update(label)
        for document in documents:
            encoded = document.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, byteorder="big"))
            digest.update(encoded)
    return digest.hexdigest()


class TrainingEngine:
    """Train a fixed neural bigram with mini-batches and held-out validation."""

    checkpoint_format_version = 1

    def __init__(
        self,
        model: NeuralBigramModel,
        data: CharacterDataSplit,
        config: TrainingConfig,
    ) -> None:
        if model.vocab_size != data.vocabulary.size:
            raise ValueError("Model vocabulary size does not match the prepared dataset.")
        if (
            data.train_inputs.numel() == 0
            or data.validation_inputs.numel() == 0
            or data.train_inputs.shape != data.train_targets.shape
            or data.validation_inputs.shape != data.validation_targets.shape
        ):
            raise ValueError("Training and validation splits must both contain character pairs.")
        self.config = config
        self.data = data
        self.device = select_device(config.device)
        self.model = model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        if config.scheduler == "cosine":
            assert config.scheduler_steps is not None
            self.scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = (
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer, T_max=config.scheduler_steps
                )
            )
        else:
            self.scheduler = None
        self.batch_sampler = StatefulBatchSampler(
            data.train_inputs.numel(), config.batch_size, config.seed
        )
        self.global_step = 0
        self.history: List[Dict[str, Any]] = []
        self.started_at = time.monotonic()
        self.elapsed_offset = 0.0

    def _loss_for(self, inputs: Tensor, targets: Tensor) -> Tensor:
        inputs = inputs.to(self.device)
        targets = targets.to(self.device)
        logits = self.model(inputs)
        loss = next_character_loss(logits, targets)
        if not bool(torch.isfinite(loss).item()):
            raise FloatingPointError("Training or validation produced a non-finite loss.")
        return loss

    def training_loss(self) -> float:
        """Measure the full training-pair loss without updating parameters."""
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                loss = self._loss_for(self.data.train_inputs, self.data.train_targets)
            return float(loss.item())
        finally:
            self.model.train(was_training)

    def evaluate(self, batch_count: Optional[int] = None) -> float:
        """Return weighted validation loss without changing weights or mode."""
        limit = self.config.evaluation_batch_count if batch_count is None else batch_count
        if limit is not None and (
            not isinstance(limit, int) or isinstance(limit, bool) or limit < 1
        ):
            raise ValueError("Evaluation batch count must be a positive integer or None.")
        was_training = self.model.training
        self.model.eval()
        total_loss = 0.0
        total_examples = 0
        batch_size = self.config.batch_size
        try:
            with torch.no_grad():
                sample_count = self.data.validation_inputs.numel()
                evaluated_batches = 0
                for start in range(0, sample_count, batch_size):
                    if limit is not None and evaluated_batches >= limit:
                        break
                    end = min(start + batch_size, sample_count)
                    inputs = self.data.validation_inputs[start:end]
                    targets = self.data.validation_targets[start:end]
                    loss = self._loss_for(inputs, targets)
                    count = end - start
                    total_loss += float(loss.item()) * count
                    total_examples += count
                    evaluated_batches += 1
        finally:
            self.model.train(was_training)
        if total_examples == 0:
            raise ValueError("Validation split contains no examples to evaluate.")
        validation_loss = total_loss / total_examples
        if not math.isfinite(validation_loss):
            raise FloatingPointError("Validation produced a non-finite loss.")
        return validation_loss

    def train(self, steps: Optional[int] = None) -> List[Dict[str, Any]]:
        """Run a number of mini-batch updates and return the appended history."""
        requested_steps = self.config.steps if steps is None else steps
        if (
            not isinstance(requested_steps, int)
            or isinstance(requested_steps, bool)
            or requested_steps < 1
        ):
            raise ValueError("Training steps must be a positive integer.")
        previous_history_length = len(self.history)
        self.model.train()
        for local_step in range(requested_steps):
            indices = self.batch_sampler.next_indices()
            inputs = self.data.train_inputs[indices].to(self.device)
            targets = self.data.train_targets[indices].to(self.device)
            learning_rate = float(self.optimizer.param_groups[0]["lr"])
            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(inputs)
            loss = next_character_loss(logits, targets)
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError("Training produced a non-finite loss.")
            loss.backward()
            gradients = [parameter.grad for parameter in self.model.parameters()]
            if not gradients or any(
                gradient is None or not bool(torch.isfinite(gradient).all().item())
                for gradient in gradients
            ):
                raise FloatingPointError("Training produced missing or non-finite gradients.")
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()

            self.global_step += 1
            should_validate = (
                self.global_step % self.config.validation_interval == 0
                or local_step == requested_steps - 1
            )
            validation_loss = self.evaluate() if should_validate else None
            self.history.append(
                {
                    "step": self.global_step,
                    "training_loss": float(loss.detach().item()),
                    "validation_loss": validation_loss,
                    "learning_rate": learning_rate,
                    "elapsed_seconds": self.elapsed_offset
                    + time.monotonic()
                    - self.started_at,
                }
            )
            if (
                self.config.checkpoint_interval > 0
                and self.global_step % self.config.checkpoint_interval == 0
            ):
                self.save_checkpoint()

        self.save_checkpoint()
        return self.history[previous_history_length:]

    def _mps_rng_state(self) -> Optional[Tensor]:
        if (
            torch.backends.mps.is_available()
            and hasattr(torch, "mps")
            and hasattr(torch.mps, "get_rng_state")
        ):
            return torch.mps.get_rng_state().cpu()
        return None

    def checkpoint_state(self) -> Dict[str, Any]:
        """Build a local, weights-only-compatible checkpoint dictionary."""
        return {
            "format_version": self.checkpoint_format_version,
            "model_state": {
                name: tensor.detach().cpu().clone()
                for name, tensor in self.model.state_dict().items()
            },
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict() if self.scheduler else None,
            "vocabulary": list(self.data.vocabulary.characters),
            "dataset_fingerprint": _dataset_fingerprint(self.data),
            "model_config": {
                "vocab_size": self.model.vocab_size,
                "embedding_dim": self.model.embedding_dim,
            },
            "training_config": self.config.to_dict(),
            "global_step": self.global_step,
            "history": self.history,
            "python_rng_state": random.getstate(),
            "torch_rng_state": torch.get_rng_state().clone(),
            "mps_rng_state": self._mps_rng_state(),
            "batch_sampler_state": self.batch_sampler.state_dict(),
            "torch_version": str(torch.__version__),
            "device": str(self.device),
        }

    def save_checkpoint(self, path: Optional[str] = None) -> str:
        """Atomically save training state under the ignored checkpoint directory."""
        destination = Path(path) if path is not None else self.config.checkpoint_dir / "latest.pt"
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = destination.with_name(destination.name + ".tmp")
        torch.save(self.checkpoint_state(), temporary_path)
        temporary_path.replace(destination)
        return str(destination)

    def load_checkpoint(self, path: str, restore_rng: bool = True) -> None:
        """Restore compatible model, optimizer, scheduler, sampler, and RNG state."""
        payload = read_checkpoint(path)
        vocabulary = payload.get("vocabulary")
        expected_vocabulary = list(self.data.vocabulary.characters)
        if vocabulary != expected_vocabulary:
            raise ValueError("Checkpoint vocabulary does not match the prepared dataset.")
        if payload.get("dataset_fingerprint") != _dataset_fingerprint(self.data):
            raise ValueError("Checkpoint training/validation documents do not match this dataset.")
        model_config = payload.get("model_config")
        expected_model_config = {
            "vocab_size": self.model.vocab_size,
            "embedding_dim": self.model.embedding_dim,
        }
        if model_config != expected_model_config:
            raise ValueError("Checkpoint model architecture does not match this neural bigram.")
        saved_config = payload.get("training_config")
        if not isinstance(saved_config, dict):
            raise ValueError("Checkpoint training configuration is malformed.")
        for key in (
            "batch_size",
            "learning_rate",
            "weight_decay",
            "validation_interval",
            "seed",
            "scheduler",
            "scheduler_steps",
            "validation_fraction",
        ):
            if saved_config.get(key) != self.config.to_dict().get(key):
                raise ValueError(
                    "Checkpoint training setting {!r} does not match the current configuration.".format(
                        key
                    )
                )
        scheduler_state = payload.get("scheduler_state")
        if (self.scheduler is None) != (scheduler_state is None):
            raise ValueError("Checkpoint scheduler configuration does not match the current run.")
        model_state = payload.get("model_state")
        if not isinstance(model_state, dict):
            raise ValueError("Checkpoint is missing a valid model state dictionary.")
        current_state = self.model.state_dict()
        if model_state.keys() != current_state.keys() or any(
            not isinstance(model_state[name], Tensor)
            or model_state[name].shape != current_state[name].shape
            for name in current_state
        ):
            raise ValueError("Checkpoint model parameter shapes do not match this architecture.")
        try:
            self.model.load_state_dict(model_state, strict=True)
            self.optimizer.load_state_dict(payload["optimizer_state"])
            if self.scheduler is not None:
                self.scheduler.load_state_dict(scheduler_state)
            self.batch_sampler.load_state_dict(payload["batch_sampler_state"])
            self.global_step = int(payload["global_step"])
            self.history = list(payload["history"])
            if self.history:
                self.elapsed_offset = float(self.history[-1].get("elapsed_seconds", 0.0))
        except (KeyError, TypeError, RuntimeError, ValueError) as exc:
            raise ValueError("Checkpoint training state is malformed or incompatible.") from exc

        if restore_rng:
            python_rng_state = payload.get("python_rng_state")
            torch_rng_state = payload.get("torch_rng_state")
            if not isinstance(torch_rng_state, Tensor):
                raise ValueError("Checkpoint is missing the PyTorch RNG state.")
            try:
                random.setstate(python_rng_state)
                torch.set_rng_state(torch_rng_state.cpu())
                mps_state = payload.get("mps_rng_state")
                if (
                    mps_state is not None
                    and torch.backends.mps.is_available()
                    and hasattr(torch, "mps")
                    and hasattr(torch.mps, "set_rng_state")
                ):
                    torch.mps.set_rng_state(mps_state.cpu())
            except (TypeError, ValueError, RuntimeError) as exc:
                raise ValueError("Checkpoint contains an invalid random-number-generator state.") from exc


def read_checkpoint(path: str) -> Dict[str, Any]:
    """Read a local checkpoint using PyTorch's restricted weights-only loader."""
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError("Could not read a valid checkpoint at {!r}.".format(path)) from exc
    if not isinstance(payload, dict) or payload.get("format_version") != 1:
        raise ValueError("Checkpoint is malformed or uses an unsupported format version.")
    required = {
        "model_state",
        "optimizer_state",
        "scheduler_state",
        "vocabulary",
        "dataset_fingerprint",
        "model_config",
        "training_config",
        "global_step",
        "history",
        "python_rng_state",
        "torch_rng_state",
        "batch_sampler_state",
        "mps_rng_state",
        "device",
        "torch_version",
    }
    missing = required.difference(payload)
    if missing:
        raise ValueError("Checkpoint is missing required fields: {}.".format(sorted(missing)))
    if not isinstance(payload["training_config"], dict):
        raise ValueError("Checkpoint training configuration is malformed.")
    if not isinstance(payload["history"], list) or any(
        not isinstance(item, dict) for item in payload["history"]
    ):
        raise ValueError("Checkpoint loss history is malformed.")
    if (
        not isinstance(payload["global_step"], int)
        or isinstance(payload["global_step"], bool)
        or payload["global_step"] < 0
    ):
        raise ValueError("Checkpoint training step is malformed.")
    if not isinstance(payload["optimizer_state"], dict):
        raise ValueError("Checkpoint optimizer state is malformed.")
    if not isinstance(payload["batch_sampler_state"], dict):
        raise ValueError("Checkpoint batch sampler state is malformed.")
    return payload


def load_neural_bigram_checkpoint(
    path: str,
    device: str = "auto",
) -> tuple[NeuralBigramModel, CharacterVocabulary, Dict[str, Any]]:
    """Load a model and its exact vocabulary from a compatible checkpoint."""
    payload = read_checkpoint(path)
    characters = payload.get("vocabulary")
    if not isinstance(characters, list) or any(
        not isinstance(character, str) for character in characters
    ):
        raise ValueError("Checkpoint vocabulary is malformed.")
    try:
        vocabulary = CharacterVocabulary(characters)
    except (TypeError, ValueError) as exc:
        raise ValueError("Checkpoint vocabulary is malformed.") from exc
    model_config = payload.get("model_config")
    if model_config != {
        "vocab_size": vocabulary.size,
        "embedding_dim": NeuralBigramModel.embedding_dim,
    }:
        raise ValueError("Checkpoint model architecture is incompatible.")
    selected_device = select_device(device)
    model = NeuralBigramModel(vocabulary.size)
    state = payload.get("model_state")
    if not isinstance(state, dict):
        raise ValueError("Checkpoint is missing a valid model state dictionary.")
    try:
        model.load_state_dict(state, strict=True)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ValueError("Checkpoint model parameters are incompatible.") from exc
    model.to(selected_device)
    return model, vocabulary, payload
