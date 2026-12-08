"""Token sampling utilities for autoregressive text generation."""

from __future__ import annotations

import math
from typing import Optional, Sequence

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


def apply_repetition_penalty(
    logits: Tensor,
    token_ids: Sequence[int],
    *,
    penalty: float,
) -> None:
    """Down-weight logits for token IDs already present in ``token_ids``.

    Uses the standard signed repetition-penalty rule: positive logits are
    divided by ``penalty``, negative logits are multiplied by ``penalty``.
    Mutates ``logits`` in place. No-op when ``penalty`` is ``1.0`` or the
    context is empty.
    """
    if penalty == 1.0 or not token_ids:
        return
    if not isinstance(penalty, (int, float)) or isinstance(penalty, bool):
        raise ValueError("penalty must be a finite float >= 1.0.")
    penalty_f = float(penalty)
    if not math.isfinite(penalty_f) or penalty_f < 1.0:
        raise ValueError("penalty must be a finite float >= 1.0.")
    unique_ids = {int(token_id) for token_id in token_ids}
    for token_id in unique_ids:
        if token_id < 0 or token_id >= logits.numel():
            continue
        score = logits[token_id]
        if score > 0:
            logits[token_id] = score / penalty_f
        else:
            logits[token_id] = score * penalty_f


def apply_no_repeat_ngram(
    logits: Tensor,
    token_ids: Sequence[int],
    *,
    ngram_size: int,
) -> None:
    """Ban tokens that would complete an ``n``-gram already seen in ``token_ids``.

    Mutates ``logits`` in place. No-op when ``ngram_size`` is ``0`` or below
    or the context is shorter than ``ngram_size - 1``.
    """
    if ngram_size <= 0:
        return
    if len(token_ids) < ngram_size - 1:
        return
    prefix = tuple(token_ids[-(ngram_size - 1) :])
    banned: set[int] = set()
    for index in range(len(token_ids) - ngram_size + 1):
        if tuple(token_ids[index : index + ngram_size - 1]) == prefix:
            banned.add(int(token_ids[index + ngram_size - 1]))
    for token_id in banned:
        if 0 <= token_id < logits.numel():
            logits[token_id] = float("-inf")


def _apply_top_p_filter(scaled: Tensor, top_p: float) -> Tensor:
    """Zero out logits outside the smallest nucleus with cumulative prob >= top_p."""
    if top_p >= 1.0:
        return scaled
    sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    remove = cumulative > top_p
    if remove.numel() > 1:
        remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    filtered = scaled.clone()
    filtered[sorted_indices[remove]] = float("-inf")
    return filtered


def sample_next_token(
    logits: Tensor,
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    greedy: bool = False,
    generator: Optional[torch.Generator] = None,
) -> int:
    """Select the next token ID from a 1D vector of raw vocabulary logits.

    Args:
        logits: 1D tensor of shape ``[vocab_size]``.
        temperature: Sampling temperature (``0.0`` selects greedy decoding).
        top_k: If positive, restrict sampling to the ``top_k`` highest logits.
        top_p: Nucleus sampling cutoff in ``(0, 1]``. ``1.0`` disables top-p.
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

    if not isinstance(top_p, (int, float)) or isinstance(top_p, bool):
        raise ValueError("top_p must be a finite float in (0, 1].")
    top_p_f = float(top_p)
    if not math.isfinite(top_p_f) or top_p_f <= 0.0 or top_p_f > 1.0:
        raise ValueError("top_p must be a finite float in (0, 1].")

    # Move to CPU float32 for numerically stable, device-agnostic sampling.
    work_logits = logits.detach().to(device="cpu", dtype=torch.float32)

    if torch.isnan(work_logits).any() or torch.isposinf(work_logits).any():
        raise ValueError("Logits contain non-finite values (NaN or +inf).")
    if not torch.isfinite(work_logits).any():
        raise ValueError("Logits contain no finite values.")

    if greedy or temperature_f == 0.0:
        filtered = work_logits
        if top_p_f < 1.0:
            filtered = _apply_top_p_filter(work_logits, top_p_f)
        if top_k > 0 and top_k < filtered.numel():
            top_values, _ = torch.topk(filtered, top_k)
            cutoff = top_values[-1]
            filtered = torch.where(
                filtered >= cutoff,
                filtered,
                torch.tensor(float("-inf"), dtype=filtered.dtype),
            )
        return int(torch.argmax(filtered).item())

    scaled = work_logits / temperature_f

    if top_k > 0 and top_k < scaled.numel():
        top_values, _ = torch.topk(scaled, top_k)
        cutoff = top_values[-1]
        scaled = torch.where(
            scaled >= cutoff,
            scaled,
            torch.tensor(float("-inf"), dtype=scaled.dtype),
        )

    scaled = _apply_top_p_filter(scaled, top_p_f)

    probs = torch.softmax(scaled, dim=-1)
    if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
        raise ValueError("Sampling produced an invalid probability distribution.")

    if generator is None:
        generator = make_generator(None)

    next_id = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(next_id.item())
