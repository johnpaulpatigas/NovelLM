"""Validated, compact configuration for the M1.4 training engine."""

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class TrainingConfig:
    """Settings that directly control data, optimization, evaluation, and saves."""

    steps: int = 500
    batch_size: int = 32
    learning_rate: float = 0.01
    weight_decay: float = 0.01
    validation_interval: int = 25
    evaluation_batch_count: Optional[int] = None
    seed: int = 17
    device: str = "auto"
    scheduler: Optional[str] = "cosine"
    scheduler_steps: Optional[int] = None
    validation_fraction: float = 0.1
    checkpoint_dir: Path = Path("checkpoints")
    checkpoint_interval: int = 100

    def __post_init__(self) -> None:
        if not isinstance(self.steps, int) or isinstance(self.steps, bool) or self.steps < 1:
            raise ValueError("Training steps must be a positive integer.")
        if (
            not isinstance(self.batch_size, int)
            or isinstance(self.batch_size, bool)
            or self.batch_size < 1
        ):
            raise ValueError("Batch size must be a positive integer.")
        if not isinstance(self.learning_rate, (int, float)) or isinstance(
            self.learning_rate, bool
        ):
            raise ValueError("Learning rate must be finite and greater than zero.")
        if not math.isfinite(float(self.learning_rate)) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be finite and greater than zero.")
        if not isinstance(self.weight_decay, (int, float)) or isinstance(
            self.weight_decay, bool
        ):
            raise ValueError("Weight decay must be finite and non-negative.")
        if not math.isfinite(float(self.weight_decay)) or self.weight_decay < 0:
            raise ValueError("Weight decay must be finite and non-negative.")
        if (
            not isinstance(self.validation_interval, int)
            or isinstance(self.validation_interval, bool)
            or self.validation_interval < 1
        ):
            raise ValueError("Validation interval must be a positive integer.")
        if self.evaluation_batch_count is not None and (
            not isinstance(self.evaluation_batch_count, int)
            or isinstance(self.evaluation_batch_count, bool)
            or self.evaluation_batch_count < 1
        ):
            raise ValueError("Evaluation batch count must be a positive integer or None.")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ValueError("Random seed must be an integer.")
        if self.device not in ("auto", "cpu", "mps"):
            raise ValueError("Device must be 'auto', 'cpu', or 'mps'.")
        if self.scheduler not in (None, "cosine"):
            raise ValueError("Scheduler must be 'cosine' or None.")
        if self.scheduler is None:
            if self.scheduler_steps is not None:
                raise ValueError("scheduler_steps must be omitted when scheduling is disabled.")
        elif self.scheduler_steps is not None and (
            not isinstance(self.scheduler_steps, int)
            or isinstance(self.scheduler_steps, bool)
            or self.scheduler_steps < 1
        ):
            raise ValueError("Scheduler duration must be a positive integer.")
        if (
            not isinstance(self.validation_fraction, (int, float))
            or isinstance(self.validation_fraction, bool)
            or not math.isfinite(float(self.validation_fraction))
            or not 0.0 < self.validation_fraction < 1.0
        ):
            raise ValueError("Validation fraction must be strictly between 0 and 1.")
        if (
            not isinstance(self.checkpoint_interval, int)
            or isinstance(self.checkpoint_interval, bool)
            or self.checkpoint_interval < 0
        ):
            raise ValueError("Checkpoint interval must be a non-negative integer.")
        if not isinstance(self.checkpoint_dir, (str, Path)) or (
            isinstance(self.checkpoint_dir, str) and not self.checkpoint_dir.strip()
        ):
            raise ValueError("Checkpoint directory must be a non-empty path.")
        if self.scheduler == "cosine" and self.scheduler_steps is None:
            object.__setattr__(self, "scheduler_steps", self.steps)
        object.__setattr__(self, "checkpoint_dir", Path(self.checkpoint_dir))

    def to_dict(self) -> Dict[str, Any]:
        """Return a serialization-friendly representation."""
        values = asdict(self)
        values["checkpoint_dir"] = str(self.checkpoint_dir)
        return values

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "TrainingConfig":
        """Rebuild a validated config from checkpoint metadata."""
        try:
            return cls(**values)
        except (TypeError, ValueError) as exc:
            raise ValueError("Checkpoint contains an invalid training configuration.") from exc
