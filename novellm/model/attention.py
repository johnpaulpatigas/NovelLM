"""Causal self-attention building blocks.

This module implements scaled dot-product causal self-attention and
multi-head causal self-attention using plain PyTorch tensor operations.

Mask semantics
--------------
The dataset pipeline provides ``attention_mask`` with shape ``[B, T]`` where
``1`` marks a real token and ``0`` marks right-padding. For self-attention,
that mask is interpreted as a *key-padding mask*: padded key/value positions
must not receive attention.

The causal mask is separate. It prevents every query position from attending
to future key positions. The final attention mask allows attention only where
both masks allow it.

The dataset's ``loss_mask`` is intentionally not used here. Loss masking is a
training/objective concern; attention masking controls information flow.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def create_causal_mask(
    seq_len: int,
    *,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.bool,
) -> Tensor:
    """Return a causal mask with shape ``[1, 1, seq_len, seq_len]``.

    ``True``/``1`` means the query position may attend to the key position.
    Positions with ``key_index > query_index`` are disallowed.
    """
    if not isinstance(seq_len, int) or seq_len < 1:
        raise ValueError("seq_len must be a positive integer.")
    mask = torch.tril(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool))
    mask = mask.unsqueeze(0).unsqueeze(0)
    if dtype == torch.bool:
        return mask
    return mask.to(dtype=dtype)


def create_decoder_causal_mask(
    query_len: int,
    key_len: int,
    *,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.bool,
) -> Tensor:
    """Causal mask for decoder attention with optional cached keys.

    Query index ``q`` at absolute position ``key_len - query_len + q`` may attend
    to keys at indices ``0 .. key_len - query_len + q`` inclusive.
    """
    if query_len < 1 or key_len < 1:
        raise ValueError("query_len and key_len must be positive integers.")
    if query_len > key_len:
        raise ValueError(
            "query_len must not exceed key_len; got query_len={} key_len={}.".format(
                query_len, key_len
            )
        )
    query_index = torch.arange(query_len, device=device).view(query_len, 1)
    key_index = torch.arange(key_len, device=device).view(1, key_len)
    absolute_query = key_len - query_len + query_index
    mask = key_index <= absolute_query
    mask = mask.unsqueeze(0).unsqueeze(0)
    if dtype == torch.bool:
        return mask
    return mask.to(dtype=dtype)


def _validate_qkv(q: Tensor, k: Tensor, v: Tensor) -> None:
    for name, tensor in ("q", q), ("k", k), ("v", v):
        if not isinstance(tensor, Tensor):
            raise TypeError("{} must be a torch.Tensor.".format(name))
        if tensor.ndim != 3:
            raise ValueError(
                "{} must have shape [batch_size, seq_len, dim]; got {}.".format(
                    name, tuple(tensor.shape)
                )
            )
    if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
        raise ValueError("q, k, and v must have the same batch size.")
    if k.shape[1] != v.shape[1]:
        raise ValueError("k and v must have the same sequence length.")
    if q.shape[2] != k.shape[2]:
        raise ValueError("q and k must have the same feature dimension.")
    if q.shape[0] < 1 or q.shape[1] < 1 or k.shape[1] < 1 or q.shape[2] < 1:
        raise ValueError("q, k, and v must not contain empty dimensions.")


def _normalize_attention_mask(
    attention_mask: Optional[Tensor],
    *,
    batch_size: int,
    query_len: int,
    key_len: int,
    device: torch.device,
) -> Optional[Tensor]:
    """Normalize a mask to boolean shape ``[B, 1, Q, K]`` where True keeps."""
    if attention_mask is None:
        return None
    if not isinstance(attention_mask, Tensor):
        raise TypeError("attention_mask must be a torch.Tensor or None.")

    if attention_mask.ndim == 2:
        # Dataset key-padding mask: [B, T] with 1=real, 0=pad.
        if attention_mask.shape != (batch_size, key_len):
            raise ValueError(
                "A 2D attention_mask must have shape [batch_size, key_len] = "
                "[{}, {}]; got {}.".format(batch_size, key_len, tuple(attention_mask.shape))
            )
        mask = attention_mask.to(device=device) != 0
        return mask[:, None, None, :].expand(batch_size, 1, query_len, key_len)

    if attention_mask.ndim == 3:
        # [B, Q, K]
        if attention_mask.shape != (batch_size, query_len, key_len):
            raise ValueError(
                "A 3D attention_mask must have shape [batch_size, query_len, key_len] = "
                "[{}, {}, {}]; got {}.".format(
                    batch_size, query_len, key_len, tuple(attention_mask.shape)
                )
            )
        return (attention_mask.to(device=device) != 0).unsqueeze(1)

    if attention_mask.ndim == 4:
        if attention_mask.shape[1] != 1:
            raise ValueError(
                "A 4D attention_mask must have shape [batch_size, 1, query_len, key_len]."
            )
        if attention_mask.shape != (batch_size, 1, query_len, key_len):
            raise ValueError(
                "A 4D attention_mask must have shape [batch_size, 1, query_len, key_len] = "
                "[{}, 1, {}, {}]; got {}.".format(
                    batch_size, query_len, key_len, tuple(attention_mask.shape)
                )
            )
        mask = attention_mask.to(device=device)
        if mask.dtype == torch.bool:
            return mask
        # Additive mask: 0 keeps, -inf blocks.
        return mask > float("-inf") / 2

    raise ValueError(
        "attention_mask must have 2, 3, or 4 dimensions; got {}.".format(
            attention_mask.ndim
        )
    )


class CausalSelfAttention(nn.Module):
    """Scaled dot-product self-attention with a causal mask.

    This module computes attention for already-projected query/key/value
    tensors. It is intentionally small and explicit so the causal mask and
    masking behavior can be tested directly.

    Inputs:
        q, k, v: ``[batch_size, seq_len, d_k]`` tensors.

    Returns:
        output: ``[batch_size, seq_len, d_v]``
        attention_weights: ``[batch_size, seq_len, seq_len]``
    """

    def __init__(self, dropout: float = 0.0):
        super().__init__()
        if not isinstance(dropout, (int, float)) or isinstance(dropout, bool):
            raise ValueError("dropout must be a float in [0.0, 1.0).")
        dropout_value = float(dropout)
        if not 0.0 <= dropout_value < 1.0:
            raise ValueError("dropout must be a float in [0.0, 1.0).")
        self.dropout_prob = dropout_value
        self.dropout = nn.Dropout(dropout_value)

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        attention_mask: Optional[Tensor] = None,
        *,
        return_attention: bool = False,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        _validate_qkv(q, k, v)
        batch_size, query_len, d_k = q.shape
        key_len = k.shape[1]

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
        causal = create_decoder_causal_mask(
            query_len, key_len, device=scores.device, dtype=torch.bool
        )
        keep = causal.expand(batch_size, 1, query_len, key_len)

        extra = _normalize_attention_mask(
            attention_mask,
            batch_size=batch_size,
            query_len=query_len,
            key_len=key_len,
            device=scores.device,
        )
        if extra is not None:
            keep = keep & extra

        allowed = keep.squeeze(1)
        masked_scores = scores.masked_fill(~allowed, float("-inf"))
        # Numerical stability: subtract max over allowed positions.
        max_scores = masked_scores.max(dim=-1, keepdim=True).values
        max_scores = torch.where(
            torch.isfinite(max_scores), max_scores, torch.zeros_like(max_scores)
        )
        stabilized = masked_scores - max_scores
        # A query row with no allowed keys would otherwise run softmax over an
        # all -inf row. ``torch.where`` can hide the resulting NaNs from the
        # forward output, but the softmax backward pass still produces non-finite
        # gradients (NaN * 0). Replace the scores of fully masked rows with a
        # finite constant before softmax, then zero those rows below. The
        # resulting zeros and their gradients remain finite.
        row_has_allowed = allowed.any(dim=-1, keepdim=True)
        stabilized = torch.where(
            row_has_allowed, stabilized, torch.zeros_like(stabilized)
        )
        attention_weights = torch.softmax(stabilized, dim=-1)
        # Fully masked query rows (e.g. pathological all-pad masks) carry no
        # information and should contribute exactly zero.
        attention_weights = torch.where(
            allowed, attention_weights, torch.zeros_like(attention_weights)
        )
        attention_weights = self.dropout(attention_weights)

        output = torch.matmul(attention_weights, v)
        if return_attention:
            return output, attention_weights
        return output, None


class MultiHeadCausalSelfAttention(nn.Module):
    """Multi-head causal self-attention.

    The input is projected into queries, keys, and values, split into heads,
    masked with a causal (and optional key-padding) mask, recombined, and
    projected back to ``d_model``.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        if not isinstance(d_model, int) or isinstance(d_model, bool) or d_model < 1:
            raise ValueError("d_model must be a positive integer.")
        if not isinstance(n_heads, int) or isinstance(n_heads, bool) or n_heads < 1:
            raise ValueError("n_heads must be a positive integer.")
        if d_model % n_heads != 0:
            raise ValueError(
                "d_model must be divisible by n_heads; got d_model={} and n_heads={}.".format(
                    d_model, n_heads
                )
            )
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.output_projection = nn.Linear(d_model, d_model)
        self.attention = CausalSelfAttention(dropout=dropout)
        self.output_dropout = nn.Dropout(float(dropout))

    def _split_heads(self, x: Tensor) -> Tensor:
        # [B, T, D] -> [B, H, T, Dh]
        batch_size, seq_len, _ = x.shape
        x = x.view(batch_size, seq_len, self.n_heads, self.head_dim)
        return x.transpose(1, 2)

    def _combine_heads(self, x: Tensor) -> Tensor:
        # [B, H, T, Dh] -> [B, T, D]
        batch_size, _, seq_len, _ = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(batch_size, seq_len, self.d_model)

    def forward(
        self,
        x: Tensor,
        attention_mask: Optional[Tensor] = None,
        *,
        past_key_value: Optional[Tuple[Tensor, Tensor]] = None,
        return_attention: bool = False,
    ) -> Tuple[Tensor, Optional[Tensor], Optional[Tuple[Tensor, Tensor]]]:
        if not isinstance(x, Tensor):
            raise TypeError("x must be a torch.Tensor.")
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(
                "x must have shape [batch_size, seq_len, {}]; got {}.".format(
                    self.d_model, tuple(x.shape)
                )
            )
        batch_size, seq_len, _ = x.shape
        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        # Merge heads into batch dimension for the shared scaled-dot-product
        # implementation. Each head is an independent attention computation.
        q = q.reshape(batch_size * self.n_heads, seq_len, self.head_dim)
        k = k.reshape(batch_size * self.n_heads, seq_len, self.head_dim)
        v = v.reshape(batch_size * self.n_heads, seq_len, self.head_dim)

        if past_key_value is not None:
            past_k, past_v = past_key_value
            if past_k.shape != past_v.shape:
                raise ValueError("past_key_value keys and values must share shape.")
            if past_k.shape[0] != batch_size * self.n_heads:
                raise ValueError(
                    "past_key_value batch dimension must match batch_size * n_heads."
                )
            k = torch.cat([past_k, k], dim=1)
            v = torch.cat([past_v, v], dim=1)

        key_len = k.shape[1]

        expanded_mask = attention_mask
        if attention_mask is not None and isinstance(attention_mask, Tensor):
            if attention_mask.ndim == 2:
                if attention_mask.shape[1] != key_len:
                    raise ValueError(
                        "2D attention_mask key length must match total key length."
                    )
                # [B, K] -> [B*H, K]
                expanded_mask = attention_mask.repeat_interleave(self.n_heads, dim=0)
            elif attention_mask.ndim == 3:
                expanded_mask = attention_mask.repeat_interleave(self.n_heads, dim=0)
            elif attention_mask.ndim == 4:
                expanded_mask = attention_mask.repeat_interleave(self.n_heads, dim=0)
            else:
                raise ValueError("attention_mask has unsupported rank.")

        context, weights = self.attention(
            q,
            k,
            v,
            attention_mask=expanded_mask,
            return_attention=return_attention,
        )
        context = context.view(batch_size, self.n_heads, seq_len, self.head_dim)
        combined = self._combine_heads(context)
        output = self.output_projection(combined)
        output = self.output_dropout(output)

        if return_attention and weights is not None:
            weights = weights.view(batch_size, self.n_heads, seq_len, key_len)

        present = (k, v)
        return output, weights, present
