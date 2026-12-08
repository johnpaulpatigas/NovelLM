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
        top_p: Nucleus (top-p) sampling cutoff in ``(0, 1]``. ``1.0`` disables
            top-p filtering. Applied after top-k when both are set.
        repetition_penalty: Value ``>= 1.0``. Tokens already present in the
            generation context have their logits penalized; ``1.0`` disables
            the penalty.
        seed: Optional random seed for reproducible sampling. When ``None``,
            a local unseeded generator is used.
        greedy: If ``True``, always select the highest-logit token regardless of
            ``temperature``.
        stop_on_eos: If ``True``, stop generation when the tokenizer's EOS
            token is produced (when the tokenizer defines an EOS token ID).
        min_new_tokens: Do not stop on EOS until at least this many tokens
            have been generated. ``0`` disables the minimum.
        no_repeat_ngram_size: If positive, ban sampling a token that would
            repeat an ``n``-gram already present in the context window.
            ``0`` disables n-gram blocking.
        mask_invalid_utf8_bytes: When the tokenizer exposes byte merge tokens,
            mask logits that would extend the trailing byte buffer into invalid
            UTF-8.
    """

    max_new_tokens: int = 128
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    seed: Optional[int] = None
    greedy: bool = False
    stop_on_eos: bool = True
    min_new_tokens: int = 0
    no_repeat_ngram_size: int = 0
    mask_invalid_utf8_bytes: bool = True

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

        if not isinstance(self.top_p, (int, float)) or isinstance(self.top_p, bool):
            raise ValueError("top_p must be a finite float in (0, 1].")
        top_p = float(self.top_p)
        if not math.isfinite(top_p) or top_p <= 0.0 or top_p > 1.0:
            raise ValueError("top_p must be a finite float in (0, 1].")
        object.__setattr__(self, "top_p", top_p)

        if not isinstance(self.repetition_penalty, (int, float)) or isinstance(
            self.repetition_penalty, bool
        ):
            raise ValueError("repetition_penalty must be a finite float >= 1.0.")
        repetition_penalty = float(self.repetition_penalty)
        if not math.isfinite(repetition_penalty) or repetition_penalty < 1.0:
            raise ValueError("repetition_penalty must be a finite float >= 1.0.")
        object.__setattr__(self, "repetition_penalty", repetition_penalty)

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

        if (
            not isinstance(self.min_new_tokens, int)
            or isinstance(self.min_new_tokens, bool)
            or self.min_new_tokens < 0
        ):
            raise ValueError("min_new_tokens must be a non-negative integer.")

        if (
            not isinstance(self.no_repeat_ngram_size, int)
            or isinstance(self.no_repeat_ngram_size, bool)
            or self.no_repeat_ngram_size < 0
        ):
            raise ValueError("no_repeat_ngram_size must be a non-negative integer.")

        if not isinstance(self.mask_invalid_utf8_bytes, bool):
            raise TypeError("mask_invalid_utf8_bytes must be a bool.")

        if self.min_new_tokens > self.max_new_tokens:
            raise ValueError(
                "min_new_tokens cannot exceed max_new_tokens "
                "({} > {}).".format(self.min_new_tokens, self.max_new_tokens)
            )
