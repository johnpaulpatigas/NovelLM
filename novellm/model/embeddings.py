"""Token and positional embeddings for decoder-only Transformer blocks.

Both modules are batch-first and return tensors with shape ``[B, T, D]``.
The token embedding table is learned. Positional embeddings are learned
absolute positions indexed from 0 for each sequence.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn


def _validate_token_ids(token_ids: Tensor, vocab_size: int) -> None:
    if not isinstance(token_ids, Tensor):
        raise TypeError("token_ids must be a torch.Tensor.")
    if token_ids.ndim != 2:
        raise ValueError(
            "token_ids must have shape [batch_size, seq_len]; got {}.".format(
                tuple(token_ids.shape)
            )
        )
    if token_ids.numel() == 0:
        raise ValueError("token_ids must not be empty.")
    integer_dtypes = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    if token_ids.dtype not in integer_dtypes:
        raise TypeError("token_ids must use an integer dtype.")
    minimum = int(token_ids.min().item())
    maximum = int(token_ids.max().item())
    if minimum < 0 or maximum >= vocab_size:
        raise ValueError(
            "token_ids must be in [0, {}); received range [{}, {}].".format(
                vocab_size, minimum, maximum
            )
        )


def _validate_positions(seq_len: int, max_seq_len: int, device: torch.device) -> None:
    del device
    if not isinstance(seq_len, int) or seq_len < 1:
        raise ValueError("Sequence length must be a positive integer.")
    if seq_len > max_seq_len:
        raise ValueError(
            "Sequence length {} exceeds max_seq_len {}. Learned absolute "
            "positional embeddings cannot represent positions beyond the "
            "configured maximum.".format(seq_len, max_seq_len)
        )


class TokenEmbedding(nn.Module):
    """Learned token embedding table.

    Args:
        vocab_size: Number of token IDs. Must be positive.
        d_model: Embedding width.
        padding_idx: Optional padding token ID. When provided, the padding
            embedding is initialized to zeros and kept at zero by the
            embedding lookup.
    """

    def __init__(self, vocab_size: int, d_model: int, padding_idx: Optional[int] = None):
        super().__init__()
        if not isinstance(vocab_size, int) or isinstance(vocab_size, bool) or vocab_size < 1:
            raise ValueError("vocab_size must be a positive integer.")
        if not isinstance(d_model, int) or isinstance(d_model, bool) or d_model < 1:
            raise ValueError("d_model must be a positive integer.")
        if padding_idx is not None and (
            not isinstance(padding_idx, int)
            or isinstance(padding_idx, bool)
            or padding_idx < 0
            or padding_idx >= vocab_size
        ):
            raise ValueError("padding_idx must be a valid token ID or None.")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.padding_idx = padding_idx
        self.weight = nn.Parameter(torch.empty(vocab_size, d_model))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        if self.padding_idx is not None:
            with torch.no_grad():
                self.weight[self.padding_idx].zero_()

    def forward(self, token_ids: Tensor) -> Tensor:
        """Embed token IDs.

        Args:
            token_ids: Integer tensor with shape ``[batch_size, seq_len]``.

        Returns:
            Float tensor with shape ``[batch_size, seq_len, d_model]``.
        """
        _validate_token_ids(token_ids, self.vocab_size)
        return torch.nn.functional.embedding(
            token_ids.to(dtype=torch.long),
            self.weight,
            padding_idx=self.padding_idx,
        )


class PositionalEmbedding(nn.Module):
    """Learned absolute positional embeddings.

    Position IDs are always ``0..seq_len-1`` for each sequence in the batch.
    This keeps the component simple and compatible with fixed-length causal
    training windows, but it means positions beyond ``max_seq_len`` cannot be
    represented without changing the embedding scheme.
    """

    def __init__(self, max_seq_len: int, d_model: int):
        super().__init__()
        if not isinstance(max_seq_len, int) or isinstance(max_seq_len, bool) or max_seq_len < 1:
            raise ValueError("max_seq_len must be a positive integer.")
        if not isinstance(d_model, int) or isinstance(d_model, bool) or d_model < 1:
            raise ValueError("d_model must be a positive integer.")
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.weight = nn.Parameter(torch.empty(max_seq_len, d_model))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(
        self,
        token_embeddings: Tensor,
        *,
        position_offset: int = 0,
    ) -> Tensor:
        """Return positional embeddings aligned to ``token_embeddings``.

        Args:
            token_embeddings: Float tensor with shape ``[batch_size, seq_len, d_model]``.
            position_offset: Index of the first position embedding to use (for KV-cache
                decode steps after a prefix). Defaults to ``0``.

        Returns:
            Float tensor with shape ``[batch_size, seq_len, d_model]`` where the
            same position embedding is broadcast across the batch.
        """
        if not isinstance(token_embeddings, Tensor):
            raise TypeError("token_embeddings must be a torch.Tensor.")
        if token_embeddings.ndim != 3:
            raise ValueError(
                "token_embeddings must have shape [batch_size, seq_len, d_model]; got {}.".format(
                    tuple(token_embeddings.shape)
                )
            )
        if not isinstance(position_offset, int) or isinstance(position_offset, bool):
            raise TypeError("position_offset must be an int.")
        if position_offset < 0:
            raise ValueError("position_offset must be non-negative.")
        _, seq_len, d_model = token_embeddings.shape
        if d_model != self.d_model:
            raise ValueError(
                "token_embeddings has d_model={}; expected {}.".format(
                    d_model, self.d_model
                )
            )
        end = position_offset + seq_len
        if end > self.max_seq_len:
            raise ValueError(
                "position_offset {} with seq_len {} exceeds max_seq_len {}.".format(
                    position_offset, seq_len, self.max_seq_len
                )
            )
        positions = torch.arange(
            position_offset, end, device=token_embeddings.device
        )
        position_embeddings = self.weight[positions]
        return position_embeddings.unsqueeze(0).expand(token_embeddings.shape[0], -1, -1)
