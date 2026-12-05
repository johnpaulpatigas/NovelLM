"""Validated configuration for Transformer training and reproducibility.

The M3.4 training engine is deliberately separate from the M1.4 neural-bigram
engine.  This module describes only the settings needed to train the assembled
:class:`novellm.model.NovelLM` model on an M3.1 prepared dataset.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional


_DEVICES = ("auto", "cpu", "mps")
_DECAY_STRATEGIES = ("cosine", "constant")


def _is_bool(value: object) -> bool:
    return isinstance(value, bool)


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    if not isinstance(value, int) or _is_bool(value) or value < minimum:
        comparator = "positive" if minimum == 1 else "non-negative"
        raise ValueError("{} must be a {} integer.".format(name, comparator))
    return value


def _require_finite_float(name: str, value: object) -> float:
    if not isinstance(value, (int, float)) or _is_bool(value):
        raise ValueError("{} must be a finite number.".format(name))
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("{} must be a finite number.".format(name))
    return number


@dataclass(frozen=True)
class TransformerTrainingConfig:
    """Settings for deterministic, resumable Transformer training.

    Attributes:
        epochs: Number of passes over the training split.
        batch_size: Number of causal windows in one micro-batch.
        learning_rate: Peak AdamW learning rate reached after warmup.
        weight_decay: AdamW decoupled weight decay.
        adam_beta1: AdamW first-moment decay.
        adam_beta2: AdamW second-moment decay.
        adam_epsilon: AdamW denominator epsilon.
        gradient_clip_norm: Maximum global gradient norm, applied after
            accumulation and before each optimizer update. Must be positive.
        gradient_accumulation_steps: Micro-batches accumulated per optimizer
            update. The effective batch size is ``batch_size * this value``.
        warmup_steps: Optimizer updates used for linear warmup. Zero is allowed.
        lr_decay: ``"cosine"`` for warmup followed by cosine decay, or
            ``"constant"`` for warmup followed by a constant peak rate.
        min_lr_ratio: Final learning-rate ratio at the end of cosine decay.
        seed: Seed for Python, NumPy, and PyTorch random generators.
        device: ``"auto"``, ``"cpu"``, or ``"mps"``. ``"auto"`` prefers MPS only
            when PyTorch reports it as available; it never silently claims MPS.
        deterministic: When true, request PyTorch deterministic algorithms in
            addition to seeding. This is best-effort and may be unsupported by
            some MPS operators.
        checkpoint_interval: Save a checkpoint every N optimizer updates. Zero
            disables periodic saves; end-of-epoch and final saves still happen.
        logging_interval: Write a structured training record every N optimizer
            updates.
        checkpoint_dir: Directory for ``latest.pt`` and related checkpoints.
        log_path: Optional JSON Lines log destination.
        validation_batch_limit: Optional cap on validation micro-batches per
            evaluation pass. ``None`` evaluates the full validation split.
    """

    epochs: int = 1
    batch_size: int = 8
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    gradient_clip_norm: float = 1.0
    gradient_accumulation_steps: int = 1
    warmup_steps: int = 0
    lr_decay: str = "cosine"
    min_lr_ratio: float = 0.0
    seed: int = 17
    device: str = "auto"
    deterministic: bool = False
    checkpoint_interval: int = 0
    logging_interval: int = 1
    checkpoint_dir: Path = Path("checkpoints/transformer")
    log_path: Optional[Path] = None
    validation_batch_limit: Optional[int] = None

    def __post_init__(self) -> None:
        _require_int("epochs", self.epochs, minimum=1)
        _require_int("batch_size", self.batch_size, minimum=1)
        _require_int(
            "gradient_accumulation_steps",
            self.gradient_accumulation_steps,
            minimum=1,
        )
        _require_int("warmup_steps", self.warmup_steps, minimum=0)
        _require_int("checkpoint_interval", self.checkpoint_interval, minimum=0)
        _require_int("logging_interval", self.logging_interval, minimum=1)
        if not isinstance(self.seed, int) or _is_bool(self.seed):
            raise ValueError("seed must be an integer.")

        learning_rate = _require_finite_float("learning_rate", self.learning_rate)
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be greater than zero.")
        weight_decay = _require_finite_float("weight_decay", self.weight_decay)
        if weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative.")
        clip = _require_finite_float("gradient_clip_norm", self.gradient_clip_norm)
        if clip <= 0.0:
            raise ValueError("gradient_clip_norm must be greater than zero.")
        epsilon = _require_finite_float("adam_epsilon", self.adam_epsilon)
        if epsilon <= 0.0:
            raise ValueError("adam_epsilon must be greater than zero.")

        beta1 = _require_finite_float("adam_beta1", self.adam_beta1)
        beta2 = _require_finite_float("adam_beta2", self.adam_beta2)
        if not 0.0 <= beta1 < 1.0:
            raise ValueError("adam_beta1 must be in the range [0.0, 1.0).")
        if not 0.0 <= beta2 < 1.0:
            raise ValueError("adam_beta2 must be in the range [0.0, 1.0).")

        min_lr_ratio = _require_finite_float("min_lr_ratio", self.min_lr_ratio)
        if not 0.0 <= min_lr_ratio <= 1.0:
            raise ValueError("min_lr_ratio must be in the range [0.0, 1.0].")

        if self.lr_decay not in _DECAY_STRATEGIES:
            raise ValueError(
                "lr_decay must be one of {}.".format(", ".join(_DECAY_STRATEGIES))
            )
        if self.device not in _DEVICES:
            raise ValueError(
                "device must be one of {}.".format(", ".join(_DEVICES))
            )
        if not isinstance(self.deterministic, bool):
            raise ValueError("deterministic must be a bool.")

        if not isinstance(self.checkpoint_dir, (str, Path)):
            raise ValueError("checkpoint_dir must be a non-empty path.")
        if isinstance(self.checkpoint_dir, str) and not self.checkpoint_dir.strip():
            raise ValueError("checkpoint_dir must be a non-empty path.")
        if self.log_path is not None:
            if not isinstance(self.log_path, (str, Path)):
                raise ValueError("log_path must be a non-empty path or None.")
            if isinstance(self.log_path, str) and not self.log_path.strip():
                raise ValueError("log_path must be a non-empty path or None.")

        if self.validation_batch_limit is not None:
            _require_int(
                "validation_batch_limit", self.validation_batch_limit, minimum=1
            )

        object.__setattr__(self, "learning_rate", learning_rate)
        object.__setattr__(self, "weight_decay", weight_decay)
        object.__setattr__(self, "gradient_clip_norm", clip)
        object.__setattr__(self, "adam_epsilon", epsilon)
        object.__setattr__(self, "adam_beta1", beta1)
        object.__setattr__(self, "adam_beta2", beta2)
        object.__setattr__(self, "min_lr_ratio", min_lr_ratio)
        object.__setattr__(self, "checkpoint_dir", Path(self.checkpoint_dir))
        if self.log_path is not None:
            object.__setattr__(self, "log_path", Path(self.log_path))

    @property
    def effective_batch_size(self) -> int:
        """Return the number of windows contributing to one optimizer update."""
        return self.batch_size * self.gradient_accumulation_steps

    def validate_schedule_bounds(self, total_optimizer_steps: int) -> None:
        """Reject a warmup that cannot be followed by the requested decay."""
        _require_int("total_optimizer_steps", total_optimizer_steps, minimum=1)
        if self.warmup_steps >= total_optimizer_steps:
            raise ValueError(
                "warmup_steps ({}) must be smaller than the total number of "
                "optimizer updates ({}).".format(
                    self.warmup_steps, total_optimizer_steps
                )
            )

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly representation for checkpoints and reports."""
        values = asdict(self)
        values["checkpoint_dir"] = str(self.checkpoint_dir)
        values["log_path"] = None if self.log_path is None else str(self.log_path)
        return values

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "TransformerTrainingConfig":
        """Rebuild a validated configuration from checkpoint metadata."""
        if not isinstance(values, dict):
            raise ValueError("Training configuration metadata must be an object.")
        try:
            return cls(**values)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Checkpoint contains an invalid Transformer training configuration."
            ) from exc
