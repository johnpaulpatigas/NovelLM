"""Validated configuration for autoregressive text generation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class GenerationConfig:
    """Configuration for autoregressive Transformer text generation.

    Attributes:
        max_new_tokens: Maximum number of new tokens to generate. Must be a
            non-negative integer (0 returns the prompt unchanged).
        temperature: Sampling temperature. Must be a finite non-negative float.
            ``0.0`` selects greedy decoding.
        top_k: Top-k filtering cutoff. ``0`` disables top-k filtering; a
            positive integer restricts sampling to the ``k`` highest-logit
            tokens.
        seed: Optional random seed for reproducible sampling. When ``None``,
            a local unseeded generator is used.
        greedy: If ``True``, always select the highest-logit token regardless of
            ``temperature``.
        stop_on_eos: If ``True``, stop generation when the tokenizer's EOS
            token is produced (when the tokenizer defines an EOS token ID).
    """

    max_new_tokens: int = 128
    temperature: float = 1.0
    top_k: int = 0
    seed: Optional[int] = None
    greedy: bool = False
    stop_on_eos: bool = True

    def __post_init__(self) -> None:
        if (
            not isinstance(self.max_new_tokens, int)
            or isinstance(self.max_new_tokens, bool)
            or self.max_new_tokens < 0
        ):
            raise ValueError("max_new_tokens must be a non-negative integer.")

        if not isinstance(self.temperature, (int, float)) or isinstance(
            self.temperature, bool
        ):
            raise ValueError("temperature must be a finite float >= 0.0.")
        temperature = float(self.temperature)
        if not math.isfinite(temperature) or temperature < 0.0:
            raise ValueError("temperature must be a finite float >= 0.0.")
        object.__setattr__(self, "temperature", temperature)

        if (
            not isinstance(self.top_k, int)
            or isinstance(self.top_k, bool)
            or self.top_k < 0
        ):
            raise ValueError("top_k must be a non-negative integer.")

        if self.seed is not None:
            if (
                not isinstance(self.seed, int)
                or isinstance(self.seed, bool)
                or self.seed < 0
            ):
                raise ValueError("seed must be a non-negative integer or None.")

        if not isinstance(self.greedy, bool):
            raise TypeError("greedy must be a bool.")

        if not isinstance(self.stop_on_eos, bool):
            raise TypeError("stop_on_eos must be a bool.")
