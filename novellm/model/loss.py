"""Masked causal next-token loss for the assembled NovelLM model.

The loss helper is deliberately small and separate from the model so the
one-token alignment and mask semantics can be tested independently. It is not
a training loop: it computes a scalar cross-entropy value and relies on
PyTorch autograd for gradients.

Alignment contract
------------------
For ``logits`` with shape ``[B, T, V]`` and ``target_ids`` with shape
``[B, T]``, ``target_ids[b, t]`` is the token that ``logits[b, t]`` should
predict. In other words, the targets are already shifted by one position
relative to the raw token sequence.

M3.1 :class:`novellm.dataset.TokenBatch` already stores ``target_ids`` as the
input sequence shifted left by one (``tokens[1:]`` while ``input_ids`` is
``tokens[:-1]``). Pass ``batch.target_ids`` and ``batch.loss_mask`` directly;
do **not** shift them again.

If you have a raw token sequence instead of an M3.1 batch, perform the single
shift yourself at the boundary::

    loss = causal_language_model_loss(logits[:, :-1, :], tokens[:, 1:])

Only positions selected by ``loss_mask`` contribute. The return value is the
mean negative log-likelihood over those positions. A mask with no valid
targets raises :class:`ValueError` instead of returning NaN.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor
from torch.nn import functional as F


def _validate_integer_tensor(name: str, tensor: Tensor) -> None:
    integer_dtypes = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    if tensor.dtype not in integer_dtypes:
        raise TypeError("{} must use an integer dtype.".format(name))


def causal_language_model_loss(
    logits: Tensor,
    target_ids: Tensor,
    loss_mask: Optional[Tensor] = None,
) -> Tensor:
    """Return the masked mean next-token cross-entropy.

    Args:
        logits: Raw (un-softmaxed) scores with shape ``[B, T, V]``.
        target_ids: Integer next-token IDs with shape ``[B, T]``, already
            aligned so ``target_ids[b, t]`` is the target for ``logits[b, t]``.
        loss_mask: Optional mask with shape ``[B, T]``. Non-zero entries
            contribute to the loss; zero entries are padding or otherwise
            invalid targets. When omitted, every position contributes.

    Returns:
        A scalar tensor: the sum of per-position negative log-likelihoods over
        valid positions divided by the number of valid positions.

    Raises:
        TypeError: If an argument has the wrong type or dtype.
        ValueError: If shapes are inconsistent, target IDs are out of range,
            no valid target positions exist, or the result is non-finite.
    """
    if not isinstance(logits, Tensor):
        raise TypeError("logits must be a torch.Tensor.")
    if logits.ndim != 3:
        raise ValueError(
            "logits must have shape [batch_size, seq_len, vocab_size]; got {}.".format(
                tuple(logits.shape)
            )
        )
    if not logits.is_floating_point():
        raise TypeError("logits must use a floating-point dtype.")

    if not isinstance(target_ids, Tensor):
        raise TypeError("target_ids must be a torch.Tensor.")
    if target_ids.ndim != 2:
        raise ValueError(
            "target_ids must have shape [batch_size, seq_len]; got {}.".format(
                tuple(target_ids.shape)
            )
        )
    _validate_integer_tensor("target_ids", target_ids)

    batch_size, seq_len, vocab_size = logits.shape
    if batch_size < 1 or seq_len < 1 or vocab_size < 1:
        raise ValueError("logits must not contain empty dimensions.")
    if tuple(target_ids.shape) != (batch_size, seq_len):
        raise ValueError(
            "target_ids must match the logits batch and sequence dimensions "
            "({}, {}); got {}.".format(
                batch_size, seq_len, tuple(target_ids.shape)
            )
        )
    if target_ids.device != logits.device:
        raise ValueError(
            "target_ids and logits must be on the same device; got {} and {}.".format(
                target_ids.device, logits.device
            )
        )

    minimum = int(target_ids.min().item())
    maximum = int(target_ids.max().item())
    if minimum < 0 or maximum >= vocab_size:
        raise ValueError(
            "target_ids must be in [0, {}); received range [{}, {}].".format(
                vocab_size, minimum, maximum
            )
        )

    if loss_mask is None:
        mask = torch.ones(
            (batch_size, seq_len), dtype=torch.bool, device=logits.device
        )
    else:
        if not isinstance(loss_mask, Tensor):
            raise TypeError("loss_mask must be a torch.Tensor or None.")
        if tuple(loss_mask.shape) != (batch_size, seq_len):
            raise ValueError(
                "loss_mask must have shape [{}, {}]; got {}.".format(
                    batch_size, seq_len, tuple(loss_mask.shape)
                )
            )
        mask = loss_mask.to(device=logits.device) != 0

    valid_positions = int(mask.sum().item())
    if valid_positions == 0:
        raise ValueError(
            "causal_language_model_loss received no valid target positions; "
            "the loss mask is empty."
        )

    per_position = F.cross_entropy(
        logits.reshape(batch_size * seq_len, vocab_size),
        target_ids.reshape(batch_size * seq_len),
        reduction="none",
    ).reshape(batch_size, seq_len)

    masked = per_position * mask.to(dtype=per_position.dtype)
    loss = masked.sum() / valid_positions
    if not bool(torch.isfinite(loss)):
        raise ValueError(
            "causal_language_model_loss produced a non-finite value; check "
            "the logits and target IDs."
        )
    return loss
