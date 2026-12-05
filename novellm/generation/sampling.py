"""Token sampling utilities for autoregressive text generation."""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor


def make_generator(seed: Optional[int]) -> torch.Generator:
    """Create a local CPU ``torch.Generator`` without touching global RNG state."""
    generator = torch.Generator(device="cpu")
    if seed is not None:
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError("seed must be a non-negative integer or None.")
        generator.manual_seed(seed)
    return generator


def sample_next_token(
    logits: Tensor,
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    greedy: bool = False,
    generator: Optional[torch.Generator] = None,
) -> int:
    """Select the next token ID from a 1D vector of raw vocabulary logits.

    Args:
        logits: 1D tensor of shape ``[vocab_size]``.
        temperature: Sampling temperature (``0.0`` selects greedy decoding).
        top_k: If positive, restrict sampling to the ``top_k`` highest logits.
        greedy: If ``True``, always return ``argmax(logits)``.
        generator: Optional CPU ``torch.Generator`` for reproducible sampling.

    Returns:
        Selected token ID as a Python ``int``.
    """
    if not isinstance(logits, Tensor):
        raise TypeError("logits must be a torch.Tensor.")
    if logits.ndim != 1 or logits.numel() == 0:
        raise ValueError("logits must be a non-empty 1D tensor of shape [vocab_size].")

    if not isinstance(temperature, (int, float)) or isinstance(temperature, bool):
        raise ValueError("temperature must be a finite float >= 0.0.")
    temperature_f = float(temperature)
    if not math.isfinite(temperature_f) or temperature_f < 0.0:
        raise ValueError("temperature must be a finite float >= 0.0.")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 0:
        raise ValueError("top_k must be a non-negative integer.")

    # Move to CPU float32 for numerically stable, device-agnostic sampling.
    work_logits = logits.detach().to(device="cpu", dtype=torch.float32)

    if torch.isnan(work_logits).any() or torch.isposinf(work_logits).any():
        raise ValueError("Logits contain non-finite values (NaN or +inf).")
    if not torch.isfinite(work_logits).any():
        raise ValueError("Logits contain no finite values.")

    if greedy or temperature_f == 0.0:
        return int(torch.argmax(work_logits).item())

    scaled = work_logits / temperature_f

    if top_k > 0 and top_k < scaled.numel():
        top_values, _ = torch.topk(scaled, top_k)
        cutoff = top_values[-1]
        scaled = torch.where(
            scaled >= cutoff,
            scaled,
            torch.tensor(float("-inf"), dtype=scaled.dtype),
        )

    probs = torch.softmax(scaled, dim=-1)
    if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
        raise ValueError("Sampling produced an invalid probability distribution.")

    if generator is None:
        generator = make_generator(None)

    next_id = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(next_id.item())
