"""Serializable warmup plus cosine/constant learning-rate scheduling.

The schedule advances once per successful optimizer update, never per raw
micro-batch.  It is deliberately independent of PyTorch's ``LRScheduler`` base
class so its state format and step semantics are explicit and easy to test.
"""

from __future__ import annotations

from __future__ import annotations

import math
from typing import Any, Dict, List

import torch

_DECAY_STRATEGIES = ("cosine", "constant")


def _as_float(name: str, value: Any) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError("{} must be a finite number.".format(name))
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("{} must be a finite number.".format(name))
    return number


class WarmupCosineScheduler:
    """Linear warmup followed by cosine decay or a constant learning rate."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        warmup_steps: int,
        total_steps: int,
        decay: str = "cosine",
        min_lr_ratio: float = 0.0,
    ) -> None:
        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("optimizer must be a torch.optim.Optimizer.")
        if (
            not isinstance(warmup_steps, int)
            or isinstance(warmup_steps, bool)
            or warmup_steps < 0
        ):
            raise ValueError("warmup_steps must be a non-negative integer.")
        if (
            not isinstance(total_steps, int)
            or isinstance(total_steps, bool)
            or total_steps < 1
        ):
            raise ValueError("total_steps must be a positive integer.")
        if warmup_steps > total_steps:
            raise ValueError("warmup_steps must not exceed total_steps.")
        if decay not in _DECAY_STRATEGIES:
            raise ValueError(
                "decay must be one of {}.".format(", ".join(_DECAY_STRATEGIES))
            )
        ratio = _as_float("min_lr_ratio", min_lr_ratio)
        if not 0.0 <= ratio <= 1.0:
            raise ValueError("min_lr_ratio must be in the range [0.0, 1.0].")

        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.decay = decay
        self.min_lr_ratio = ratio
        self.base_lrs: List[float] = [
            float(group["lr"]) for group in optimizer.param_groups
        ]
        if not self.base_lrs or any(lr <= 0.0 for lr in self.base_lrs):
            raise ValueError("Every optimizer parameter group needs a positive base LR.")
        self.last_epoch = 0
        self._apply()

    def _scale_at(self, step: int) -> float:
        if step < 0:
            step = 0
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return float(step + 1) / float(self.warmup_steps)
        if self.warmup_steps >= self.total_steps:
            return 1.0
        if self.decay == "constant":
            return 1.0
        progress = float(step - self.warmup_steps) / float(
            self.total_steps - self.warmup_steps
        )
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine

    def learning_rate_at(self, step: int, base_lr: float) -> float:
        """Return the learning rate for one base rate at an update index."""
        if not isinstance(step, int) or isinstance(step, bool):
            raise ValueError("step must be an integer.")
        base = _as_float("base_lr", base_lr)
        return base * self._scale_at(step)

    def _apply(self) -> None:
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = self.learning_rate_at(self.last_epoch, base_lr)

    def get_last_lr(self) -> List[float]:
        """Return the learning rates currently installed in the optimizer."""
        return [float(group["lr"]) for group in self.optimizer.param_groups]

    def get_lr(self) -> List[float]:
        """Alias for :meth:`get_last_lr` matching PyTorch's scheduler API."""
        return self.get_last_lr()

    def step(self, epoch: int | None = None) -> None:
        """Advance one optimizer update (or jump to an explicit index)."""
        if epoch is None:
            self.last_epoch += 1
        else:
            if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0:
                raise ValueError("epoch must be a non-negative integer or None.")
            self.last_epoch = epoch
        self._apply()

    def state_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly, resumable scheduler state."""
        return {
            "base_lrs": list(self.base_lrs),
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "decay": self.decay,
            "min_lr_ratio": self.min_lr_ratio,
            "last_epoch": self.last_epoch,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore a state produced by :meth:`state_dict`."""
        if not isinstance(state, dict):
            raise ValueError("Scheduler state must be an object.")
        required = {
            "base_lrs",
            "warmup_steps",
            "total_steps",
            "decay",
            "min_lr_ratio",
            "last_epoch",
        }
        missing = required.difference(state)
        if missing:
            raise ValueError(
                "Scheduler state is missing fields: {}.".format(sorted(missing))
            )
        base_lrs = state["base_lrs"]
        if (
            not isinstance(base_lrs, list)
            or len(base_lrs) != len(self.base_lrs)
            or any(
                not isinstance(value, (int, float)) or isinstance(value, bool)
                for value in base_lrs
            )
        ):
            raise ValueError("Scheduler state base learning rates are malformed.")
        if state["warmup_steps"] != self.warmup_steps:
            raise ValueError("Scheduler warmup does not match the current run.")
        if state["total_steps"] != self.total_steps:
            raise ValueError("Scheduler total steps do not match the current run.")
        if state["decay"] != self.decay:
            raise ValueError("Scheduler decay strategy does not match the current run.")
        if not math.isclose(
            float(state["min_lr_ratio"]), self.min_lr_ratio, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError("Scheduler minimum LR ratio does not match the current run.")
        last_epoch = state["last_epoch"]
        if (
            not isinstance(last_epoch, int)
            or isinstance(last_epoch, bool)
            or last_epoch < 0
            or last_epoch > self.total_steps
        ):
            raise ValueError("Scheduler last_epoch is malformed or out of range.")
        self.base_lrs = [float(value) for value in base_lrs]
        self.last_epoch = last_epoch
        self._apply()
