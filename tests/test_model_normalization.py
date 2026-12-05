"""Tests for layer normalization."""

import torch
import pytest

from novellm.model import LayerNorm


def test_layer_norm_normalizes_last_dimension() -> None:
    norm = LayerNorm(d_model=8)
    x = torch.randn(2, 3, 8) * 5 + 2
    out = norm(x)
    assert out.shape == x.shape
    mean = out.mean(dim=-1)
    var = out.var(dim=-1, unbiased=False)
    assert torch.allclose(mean, torch.zeros_like(mean), atol=1e-5)
    assert torch.allclose(var, torch.ones_like(var), atol=1e-4)


def test_layer_norm_has_learnable_parameters() -> None:
    norm = LayerNorm(d_model=4)
    assert torch.allclose(norm.weight, torch.ones(4))
    assert torch.allclose(norm.bias, torch.zeros(4))
    x = torch.randn(1, 2, 4)
    out = norm(x)
    out.sum().backward()
    assert norm.weight.grad is not None
    assert norm.bias.grad is not None


def test_layer_norm_validation() -> None:
    norm = LayerNorm(d_model=4)
    with pytest.raises(ValueError, match="last dimension"):
        norm(torch.randn(2, 3))
    with pytest.raises(ValueError, match="last dimension"):
        norm(torch.randn(2, 3, 5))
