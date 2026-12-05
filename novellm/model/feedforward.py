"""Position-wise feed-forward network used in Transformer blocks."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class FeedForwardNetwork(nn.Module):
    """Two-layer position-wise MLP.

    The network is applied independently to each sequence position:

        FFN(x) = W2(dropout(gelu(W1(x) + b1))) + b2

    where ``W1`` projects from ``d_model`` to ``d_ff`` and ``W2`` projects
    back to ``d_model``.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        if not isinstance(d_model, int) or isinstance(d_model, bool) or d_model < 1:
            raise ValueError("d_model must be a positive integer.")
        if not isinstance(d_ff, int) or isinstance(d_ff, bool) or d_ff < 1:
            raise ValueError("d_ff must be a positive integer.")
        if not isinstance(dropout, (int, float)) or isinstance(dropout, bool):
            raise ValueError("dropout must be a float in [0.0, 1.0).")
        dropout_value = float(dropout)
        if not 0.0 <= dropout_value < 1.0:
            raise ValueError("dropout must be a float in [0.0, 1.0).")
        self.d_model = d_model
        self.d_ff = d_ff
        self.dropout_prob = dropout_value
        self.input_projection = nn.Linear(d_model, d_ff)
        self.output_projection = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout_value)
        self.activation = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        if not isinstance(x, Tensor):
            raise TypeError("x must be a torch.Tensor.")
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(
                "x must have shape [batch_size, seq_len, {}]; got {}.".format(
                    self.d_model, tuple(x.shape)
                )
            )
        hidden = self.activation(self.input_projection(x))
        hidden = self.dropout(hidden)
        return self.output_projection(hidden)
