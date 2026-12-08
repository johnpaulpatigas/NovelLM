"""Reproducible Transformer training, validation, and resume engine.

The engine consumes M3.1 :func:`novellm.dataset.dataset_batches` batches and the
M3.3 :class:`novellm.model.NovelLM` model.  It never re-shifts targets: the
dataset already provides causal ``target_ids`` and a ``loss_mask``.

Training uses AdamW, optional gradient accumulation, gradient clipping after
accumulation, and a warmup/cosine or warmup/constant schedule that advances once
per successful optimizer update.  Validation is inference-only and aggregates
per-batch means by the number of valid target tokens.
"""

from __future__ import annotations

import copy
import json
import math
import platform
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union

import torch
from torch import Tensor

from novellm.dataset import (
    DatasetSplit,
    PreparedDataset,
    TokenBatch,
    batch_count,
    dataset_batches,
)
from novellm.dataset.tensor_cache import (
    SplitTensorCache,
    TensorBatch,
    build_split_tensor_cache,
    iter_tensor_batches,
)
from novellm.training.mps_profile import apply_mps_runtime_optimizations
from novellm.model import NovelLM, TransformerConfig, causal_language_model_loss
from novellm.training.checkpoint import (
    CHECKPOINT_FORMAT,
    CHECKPOINT_FORMAT_VERSION,
    assert_checkpoint_compatible,
    dataset_identity,
    read_transformer_checkpoint,
    save_transformer_checkpoint,
    tokenizer_identity,
)
from novellm.training.optimizer import build_adamw_optimizer, unique_trainable_parameters
from novellm.training.reproducibility import (
    capture_rng_state,
    restore_rng_state,
    seed_everything,
)
from novellm.training.scheduler import WarmupCosineScheduler
from novellm.training.transformer_config import TransformerTrainingConfig
from scripts.environment import select_device


DEFAULT_MODEL_SETTINGS: Dict[str, Any] = {
    "d_model": 128,
    "n_heads": 4,
    "d_ff": 512,
    "n_layers": 2,
    "dropout": 0.1,
    "layer_norm_eps": 1e-5,
}


def safe_perplexity(loss: float) -> float:
    """Return ``exp(loss)`` without overflowing for very large losses."""
    if not isinstance(loss, (int, float)) or isinstance(loss, bool):
        raise ValueError("loss must be a finite number.")
    value = float(loss)
    if not math.isfinite(value):
        raise ValueError("loss must be finite to compute perplexity.")
    if value < 0.0:
        raise ValueError("loss must be non-negative to compute perplexity.")
    # exp(709) is finite in float64; larger losses saturate rather than emit inf.
    return math.exp(min(value, 709.0))


def transformer_model_config(
    dataset: PreparedDataset, **overrides: Any
) -> TransformerConfig:
    """Build a small model config aligned with a prepared dataset."""
    if not isinstance(dataset, PreparedDataset):
        raise TypeError("dataset must be a PreparedDataset.")
    values = dict(DEFAULT_MODEL_SETTINGS)
    values.update(
        {
            "vocab_size": dataset.tokenizer.vocab_size,
            "max_seq_len": dataset.config.context_length,
            "pad_token_id": dataset.pad_token_id,
        }
    )
    values.update(overrides)
    return TransformerConfig(**values)


def build_transformer_model(
    dataset: PreparedDataset,
    model_config: Optional[TransformerConfig] = None,
    *,
    seed: int,
    deterministic: bool = False,
) -> NovelLM:
    """Seed and construct a randomly initialized Transformer model."""
    if not isinstance(dataset, PreparedDataset):
        raise TypeError("dataset must be a PreparedDataset.")
    config = transformer_model_config(dataset) if model_config is None else model_config
    if not isinstance(config, TransformerConfig):
        raise TypeError("model_config must be a TransformerConfig or None.")
    seed_everything(seed, deterministic=deterministic)
    return NovelLM(config)


def _group_batches(
    batches: Iterator[TokenBatch], accumulation_steps: int
) -> Iterator[List[TokenBatch]]:
    group: List[TokenBatch] = []
    for batch in batches:
        group.append(batch)
        if len(group) == accumulation_steps:
            yield group
            group = []
    if group:
        yield group


class TransformerTrainingEngine:
    """Deterministic mini-batch training for the assembled NovelLM model."""

    checkpoint_format_version = CHECKPOINT_FORMAT_VERSION

    def __init__(
        self,
        model: NovelLM,
        dataset: PreparedDataset,
        config: TransformerTrainingConfig,
        *,
        log_path: Optional[Union[str, Path]] = None,
    ) -> None:
        if not isinstance(model, NovelLM):
            raise TypeError("model must be a NovelLM instance.")
        if not isinstance(dataset, PreparedDataset):
            raise TypeError("dataset must be a PreparedDataset.")
        if not isinstance(config, TransformerTrainingConfig):
            raise TypeError("config must be a TransformerTrainingConfig.")
        if not dataset.train.sequences or not dataset.validation.sequences:
            raise ValueError(
                "Both training and validation splits must contain sequences."
            )
        if model.config.vocab_size != dataset.tokenizer.vocab_size:
            raise ValueError(
                "Model vocabulary size {} does not match dataset vocabulary size {}.".format(
                    model.config.vocab_size, dataset.tokenizer.vocab_size
                )
            )
        if model.config.pad_token_id != dataset.pad_token_id:
            raise ValueError(
                "Model padding token ID {} does not match dataset padding token ID {}.".format(
                    model.config.pad_token_id, dataset.pad_token_id
                )
            )
        if model.config.max_seq_len < dataset.config.context_length:
            raise ValueError(
                "Model max_seq_len {} is smaller than dataset context length {}.".format(
                    model.config.max_seq_len, dataset.config.context_length
                )
            )

        self.config = config
        self.dataset = dataset
        self.device = select_device(config.device)
        self.model = model.to(self.device)
        self._use_tensor_cache = self.device.type == "mps"
        self._train_tensor_cache: Optional[SplitTensorCache] = None
        self._validation_tensor_cache: Optional[SplitTensorCache] = None
        if self._use_tensor_cache:
            apply_mps_runtime_optimizations()
            self._train_tensor_cache = build_split_tensor_cache(
                dataset.train,
                pad_token_id=dataset.pad_token_id,
                context_length=dataset.config.context_length,
            )
            self._validation_tensor_cache = build_split_tensor_cache(
                dataset.validation,
                pad_token_id=dataset.pad_token_id,
                context_length=dataset.config.context_length,
            )

        self.micro_batches_per_epoch = batch_count(
            dataset.train.sequence_count, config.batch_size
        )
        if self.micro_batches_per_epoch < 1:
            raise ValueError("The training split yields no batches.")
        self.updates_per_epoch = int(
            math.ceil(
                self.micro_batches_per_epoch / float(config.gradient_accumulation_steps)
            )
        )
        self.total_optimizer_steps = config.epochs * self.updates_per_epoch
        if self.total_optimizer_steps < 1:
            raise ValueError("Training must contain at least one optimizer update.")
        if config.warmup_steps >= self.total_optimizer_steps:
            raise ValueError(
                "warmup_steps ({}) must be smaller than the total number of "
                "optimizer updates ({}).".format(
                    config.warmup_steps, self.total_optimizer_steps
                )
            )

        self.parameters = unique_trainable_parameters(self.model)
        if not self.parameters:
            raise ValueError("The model has no trainable parameters.")
        self.optimizer = build_adamw_optimizer(self.model, config)
        self.scheduler = WarmupCosineScheduler(
            self.optimizer,
            warmup_steps=config.warmup_steps,
            total_steps=self.total_optimizer_steps,
            decay=config.lr_decay,
            min_lr_ratio=config.min_lr_ratio,
        )

        self.progress: Dict[str, Any] = {
            "epoch": 0,
            "batches_in_epoch": 0,
            "optimizer_updates": 0,
            "micro_batches_seen": 0,
            "tokens_seen": 0,
            "epoch_train_loss_sum": 0.0,
            "epoch_train_tokens": 0,
            "epoch_duration_seconds": 0.0,
            "best_validation_loss": None,
        }
        self.history: List[Dict[str, Any]] = []
        self._log_path = (
            Path(log_path) if log_path is not None else config.log_path
        )
        seed_everything(config.seed, deterministic=config.deterministic)

    @property
    def optimizer_updates(self) -> int:
        return int(self.progress["optimizer_updates"])

    @property
    def epoch(self) -> int:
        return int(self.progress["epoch"])

    @property
    def finished(self) -> bool:
        return self.epoch >= self.config.epochs

    def _write_log(self, record: Dict[str, Any]) -> None:
        if self._log_path is None:
            return
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._log_path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
            )

    def _forward_loss(self, batch: Union[TokenBatch, TensorBatch]) -> tuple[Tensor, int]:
        tensors = batch.to_torch(str(self.device))
        logits = self.model(
            tensors["input_ids"], attention_mask=tensors["attention_mask"]
        )
        loss = causal_language_model_loss(
            logits, tensors["target_ids"], tensors["loss_mask"]
        )
        if not bool(torch.isfinite(loss).item()):
            raise FloatingPointError(
                "Training or validation produced a non-finite loss."
            )
        return loss, batch.target_token_count

    def _update_group(self, group: Sequence[TokenBatch]) -> Dict[str, Any]:
        if not group:
            raise ValueError("An optimizer update requires at least one batch.")
        total_tokens = sum(batch.target_token_count for batch in group)
        if total_tokens < 1:
            raise FloatingPointError(
                "An optimizer update received no valid target tokens."
            )
        if any(batch.target_token_count < 1 for batch in group):
            raise FloatingPointError(
                "Every micro-batch must contain at least one valid target token."
            )

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        learning_rate = float(self.optimizer.param_groups[0]["lr"])
        loss_sum = 0.0
        started_at = time.perf_counter()
        try:
            for batch in group:
                loss, count = self._forward_loss(batch)
                weight = float(count) / float(total_tokens)
                weighted_loss = loss * weight
                if not bool(torch.isfinite(weighted_loss).item()):
                    raise FloatingPointError(
                        "Training produced a non-finite weighted loss."
                    )
                weighted_loss.backward()
                loss_sum += float(loss.detach().item()) * count

            for parameter in self.parameters:
                if parameter.grad is None:
                    raise FloatingPointError(
                        "Training produced a missing gradient."
                    )
                if not bool(torch.isfinite(parameter.grad).all().item()):
                    raise FloatingPointError(
                        "Training produced a non-finite gradient."
                    )

            grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
                self.parameters, self.config.gradient_clip_norm
            )
            if not bool(torch.isfinite(grad_norm_tensor).item()):
                raise FloatingPointError(
                    "Training produced a non-finite gradient norm."
                )
            self.optimizer.step()
            self.scheduler.step()
        except Exception:
            self.optimizer.zero_grad(set_to_none=True)
            raise

        self.optimizer.zero_grad(set_to_none=True)
        train_loss = loss_sum / float(total_tokens)
        if not math.isfinite(train_loss):
            raise FloatingPointError("Training produced a non-finite mean loss.")
        duration = time.perf_counter() - started_at
        return {
            "train_loss": train_loss,
            "train_perplexity": safe_perplexity(train_loss),
            "valid_target_tokens": total_tokens,
            "grad_norm": float(grad_norm_tensor.detach().cpu().item()),
            "learning_rate": learning_rate,
            "micro_batches": len(group),
            "duration_seconds": duration,
            "tokens_per_second": float(total_tokens) / max(duration, 1e-9),
        }

    def evaluate(
        self, validation_batch_limit: Optional[int] = None
    ) -> Dict[str, Any]:
        """Evaluate validation loss without changing weights or scheduler state."""
        limit = (
            self.config.validation_batch_limit
            if validation_batch_limit is None
            else validation_batch_limit
        )
        if limit is not None and (
            not isinstance(limit, int) or isinstance(limit, bool) or limit < 1
        ):
            raise ValueError("validation_batch_limit must be a positive integer or None.")

        was_training = self.model.training
        self.model.eval()
        total_loss_sum = 0.0
        total_tokens = 0
        evaluated_batches = 0
        started_at = time.perf_counter()
        try:
            with torch.no_grad():
                validation_batches = self._validation_batch_iterator()
                for batch in validation_batches:
                    if limit is not None and evaluated_batches >= limit:
                        break
                    loss, count = self._forward_loss(batch)
                    total_loss_sum += float(loss.detach().cpu().item()) * count
                    total_tokens += count
                    evaluated_batches += 1
        finally:
            self.model.train(was_training)

        if total_tokens < 1:
            raise ValueError("Validation split contains no valid target tokens.")
        validation_loss = total_loss_sum / float(total_tokens)
        if not math.isfinite(validation_loss):
            raise FloatingPointError("Validation produced a non-finite loss.")
        return {
            "loss": validation_loss,
            "perplexity": safe_perplexity(validation_loss),
            "valid_target_tokens": total_tokens,
            "batches": evaluated_batches,
            "duration_seconds": time.perf_counter() - started_at,
        }

    def _validation_batch_iterator(self):
        if self._validation_tensor_cache is not None:
            return iter_tensor_batches(
                self._validation_tensor_cache,
                batch_size=self.config.batch_size,
                seed=self.config.seed,
                epoch=0,
                shuffle=False,
            )
        return dataset_batches(
            self.dataset,
            "validation",
            batch_size=self.config.batch_size,
            seed=self.config.seed,
            epoch=0,
            shuffle=False,
        )

    def _train_batch_iterator(self, epoch: int):
        if self._train_tensor_cache is not None:
            return iter_tensor_batches(
                self._train_tensor_cache,
                batch_size=self.config.batch_size,
                seed=self.config.seed,
                epoch=epoch,
                shuffle=True,
            )
        return dataset_batches(
            self.dataset,
            "train",
            batch_size=self.config.batch_size,
            seed=self.config.seed,
            epoch=epoch,
            shuffle=True,
        )

    def train(
        self, *, max_updates: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Run training and return structured records created by this call."""
        if max_updates is not None and (
            not isinstance(max_updates, int)
            or isinstance(max_updates, bool)
            or max_updates < 1
        ):
            raise ValueError("max_updates must be a positive integer or None.")
        if self.finished:
            return []

        records: List[Dict[str, Any]] = []
        updates_at_start = self.optimizer_updates
        self.model.train()

        while not self.finished:
            epoch = self.epoch
            batches = self._train_batch_iterator(epoch)
            skip = int(self.progress["batches_in_epoch"])
            if skip > self.micro_batches_per_epoch:
                raise ValueError(
                    "Checkpoint batch progress exceeds the number of training batches."
                )
            for _ in range(skip):
                try:
                    next(batches)
                except StopIteration as exc:
                    raise ValueError(
                        "Checkpoint batch progress does not match the training stream."
                    ) from exc

            stopped_early = False
            for group in _group_batches(
                batches, self.config.gradient_accumulation_steps
            ):
                if (
                    max_updates is not None
                    and self.optimizer_updates - updates_at_start >= max_updates
                ):
                    stopped_early = True
                    break

                update = self._update_group(group)
                self.progress["batches_in_epoch"] += len(group)
                self.progress["micro_batches_seen"] += len(group)
                self.progress["tokens_seen"] += update["valid_target_tokens"]
                self.progress["optimizer_updates"] += 1
                self.progress["epoch_train_loss_sum"] += (
                    update["train_loss"] * update["valid_target_tokens"]
                )
                self.progress["epoch_train_tokens"] += update["valid_target_tokens"]
                self.progress["epoch_duration_seconds"] += update["duration_seconds"]

                if self.optimizer_updates % self.config.logging_interval == 0:
                    record = {
                        "event": "update",
                        "epoch": epoch,
                        "optimizer_update": self.optimizer_updates,
                        "learning_rate": update["learning_rate"],
                        "train_loss": update["train_loss"],
                        "train_perplexity": update["train_perplexity"],
                        "grad_norm": update["grad_norm"],
                        "valid_target_tokens": update["valid_target_tokens"],
                        "micro_batches": update["micro_batches"],
                        "tokens_seen": self.progress["tokens_seen"],
                        "tokens_per_second": update["tokens_per_second"],
                        "epoch_elapsed_seconds": self.progress[
                            "epoch_duration_seconds"
                        ],
                    }
                    self._write_log(record)
                    records.append(record)

                if (
                    self.config.checkpoint_interval > 0
                    and self.optimizer_updates % self.config.checkpoint_interval == 0
                ):
                    self.save_checkpoint()

                if (
                    max_updates is not None
                    and self.optimizer_updates - updates_at_start >= max_updates
                ):
                    stopped_early = True
                    break

            if stopped_early:
                self.save_checkpoint()
                return records

            if self.progress["epoch_train_tokens"] < 1:
                raise ValueError("A completed epoch contains no valid target tokens.")
            train_loss = self.progress["epoch_train_loss_sum"] / float(
                self.progress["epoch_train_tokens"]
            )
            validation = self.evaluate()
            best = self.progress["best_validation_loss"]
            is_best = best is None or validation["loss"] < best
            if is_best:
                self.progress["best_validation_loss"] = validation["loss"]
                best = validation["loss"]

            record = {
                "event": "epoch",
                "epoch": epoch,
                "epochs_completed": epoch + 1,
                "optimizer_updates": self.optimizer_updates,
                "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
                "train_loss": train_loss,
                "train_perplexity": safe_perplexity(train_loss),
                "train_valid_target_tokens": self.progress["epoch_train_tokens"],
                "validation_loss": validation["loss"],
                "validation_perplexity": validation["perplexity"],
                "validation_valid_target_tokens": validation["valid_target_tokens"],
                "epoch_duration_seconds": self.progress["epoch_duration_seconds"],
                "validation_duration_seconds": validation["duration_seconds"],
                "best_validation_loss": best,
            }
            self.history.append(record)
            self._write_log(record)
            records.append(record)

            self.progress["epoch"] += 1
            self.progress["batches_in_epoch"] = 0
            self.progress["epoch_train_loss_sum"] = 0.0
            self.progress["epoch_train_tokens"] = 0
            self.progress["epoch_duration_seconds"] = 0.0
            self.save_checkpoint()
            if is_best:
                self.save_checkpoint(Path(self.config.checkpoint_dir) / "best.pt")

        self.save_checkpoint()
        return records

    def checkpoint_payload(self) -> Dict[str, Any]:
        """Build a complete CPU-portable checkpoint payload."""
        return {
            "format": CHECKPOINT_FORMAT,
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "created_at_utc": _utc_now_iso(),
            "model_config": self.model.config.to_dict(),
            "training_config": self.config.to_dict(),
            "model_state": {
                name: tensor.detach().cpu().clone()
                for name, tensor in self.model.state_dict().items()
            },
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "progress": copy.deepcopy(self.progress),
            "history": copy.deepcopy(self.history),
            "rng_state": capture_rng_state(),
            "dataset_identity": dataset_identity(self.dataset),
            "tokenizer_identity": tokenizer_identity(self.dataset),
            "environment": {
                "python_version": platform.python_version(),
                "torch_version": str(torch.__version__),
                "device": str(self.device),
                "mps_available": bool(
                    hasattr(torch.backends, "mps")
                    and torch.backends.mps.is_available()
                ),
            },
        }

    def save_checkpoint(
        self, path: Optional[Union[str, Path]] = None
    ) -> str:
        """Atomically save the current model, optimizer, scheduler, and RNG state."""
        destination = (
            Path(path)
            if path is not None
            else Path(self.config.checkpoint_dir) / "latest.pt"
        )
        return save_transformer_checkpoint(destination, self.checkpoint_payload())

    def load_checkpoint(
        self, path: Union[str, Path], *, restore_rng: bool = True
    ) -> Dict[str, Any]:
        """Restore and validate all state required for an exact resume."""
        payload = read_transformer_checkpoint(path)
        assert_checkpoint_compatible(
            payload,
            model_config=self.model.config,
            dataset=self.dataset,
            training_config=self.config,
        )

        scheduler_state = dict(payload["scheduler_state"])
        progress = dict(payload["progress"])
        saved_training = TransformerTrainingConfig.from_dict(
            dict(payload["training_config"])
        )
        if progress["epoch"] > self.config.epochs:
            raise ValueError("Checkpoint epoch is beyond the configured number of epochs.")
        if progress["batches_in_epoch"] > self.micro_batches_per_epoch:
            raise ValueError(
                "Checkpoint batch progress exceeds the number of training batches."
            )
        if progress["epoch"] == self.config.epochs and progress["batches_in_epoch"]:
            raise ValueError(
                "Checkpoint has finished all epochs but still records partial progress."
            )
        if progress["optimizer_updates"] > self.total_optimizer_steps:
            raise ValueError(
                "Checkpoint optimizer progress exceeds the configured schedule."
            )
        saved_total_steps = int(scheduler_state["total_steps"])
        if self.total_optimizer_steps > saved_total_steps:
            if self.config.epochs <= saved_training.epochs:
                raise ValueError(
                    "Cannot extend the LR schedule without increasing --epochs."
                )
            if progress["optimizer_updates"] != saved_total_steps:
                raise ValueError(
                    "LR schedule extension is only supported when resuming from the "
                    "end of the saved cosine schedule "
                    "(optimizer_updates must equal saved total_steps)."
                )
            if progress["epoch"] < saved_training.epochs:
                raise ValueError(
                    "LR schedule extension requires a checkpoint that finished all "
                    "saved epochs."
                )
            scheduler_state["total_steps"] = self.total_optimizer_steps
        if progress["optimizer_updates"] != scheduler_state.get("last_epoch"):
            raise ValueError(
                "Checkpoint optimizer progress and scheduler state disagree."
            )
        if progress["micro_batches_seen"] < progress["batches_in_epoch"]:
            raise ValueError("Checkpoint micro-batch progress is inconsistent.")
        if progress["epoch_train_tokens"] < 1:
            if progress["epoch_train_loss_sum"] != 0.0:
                raise ValueError("Checkpoint epoch loss progress is inconsistent.")
        elif progress["epoch_train_loss_sum"] < 0.0:
            raise ValueError("Checkpoint epoch loss progress is inconsistent.")

        try:
            self.model.load_state_dict(payload["model_state"], strict=True)
            self.optimizer.load_state_dict(payload["optimizer_state"])
            self.scheduler.load_state_dict(scheduler_state)
        except (KeyError, TypeError, RuntimeError, ValueError) as exc:
            raise ValueError(
                "Checkpoint model, optimizer, or scheduler state is incompatible."
            ) from exc

        self.progress = progress
        self.history = [dict(item) for item in payload["history"]]
        if restore_rng:
            restore_rng_state(payload["rng_state"], device=str(self.device))
        return payload


def _utc_now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def build_transformer_engine(
    dataset: PreparedDataset,
    config: TransformerTrainingConfig,
    *,
    model_config: Optional[TransformerConfig] = None,
) -> TransformerTrainingEngine:
    """Seed, construct a model, and build a training engine."""
    if not isinstance(config, TransformerTrainingConfig):
        raise TypeError("config must be a TransformerTrainingConfig.")
    model = build_transformer_model(
        dataset,
        model_config,
        seed=config.seed,
        deterministic=config.deterministic,
    )
    return TransformerTrainingEngine(model, dataset, config)


def load_transformer_engine(
    checkpoint_path: Union[str, Path],
    dataset: PreparedDataset,
    *,
    device: Optional[str] = None,
    config_overrides: Optional[Dict[str, Any]] = None,
) -> TransformerTrainingEngine:
    """Build a model and engine from checkpoint metadata, then restore state."""
    payload = read_transformer_checkpoint(checkpoint_path)
    model_config = TransformerConfig(**dict(payload["model_config"]))
    values = dict(payload["training_config"])
    if device is not None:
        values["device"] = device
    if config_overrides:
        values.update(config_overrides)
    config = TransformerTrainingConfig.from_dict(values)
    model = build_transformer_model(
        dataset, model_config, seed=config.seed, deterministic=config.deterministic
    )
    engine = TransformerTrainingEngine(model, dataset, config)
    engine.load_checkpoint(checkpoint_path)
    return engine
