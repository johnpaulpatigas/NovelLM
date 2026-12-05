"""Layer normalization for Transformer blocks."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class LayerNorm(nn.Module):
    """Normalize the last dimension of a tensor.

    This is the standard Transformer layer normalization:
    ``y = (x - mean(x)) / sqrt(var(x) + eps) * weight + bias``,
    computed over the model dimension.
    """

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        if not isinstance(d_model, int) or isinstance(d_model, bool) or d_model < 1:
            raise ValueError("d_model must be a positive integer.")
        if not isinstance(eps, (int, float)) or isinstance(eps, bool) or float(eps) <= 0.0:
            raise ValueError("eps must be a positive float.")
        self.d_model = d_model
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: Tensor) -> Tensor:
        if not isinstance(x, Tensor):
            raise TypeError("x must be a torch.Tensor.")
        if x.ndim < 1 or x.shape[-1] != self.d_model:
            raise ValueError(
                "x must have last dimension {}; got shape {}.".format(
                    self.d_model, tuple(x.shape)
                )
            )
        return torch.nn.functional.layer_norm(
            x, (self.d_model,), self.weight, self.bias, self.eps
        )
