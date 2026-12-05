"""Tests for the position-wise feed-forward network."""

import torch
import pytest

from novellm.model import FeedForwardNetwork


def test_feedforward_shape_and_gradients() -> None:
    ffn = FeedForwardNetwork(d_model=16, d_ff=32, dropout=0.0)
    x = torch.randn(2, 5, 16, requires_grad=True)
    out = ffn(x)
    assert out.shape == (2, 5, 16)
    out.sum().backward()
    assert x.grad is not None
    for param in ffn.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()


def test_feedforward_is_position_wise() -> None:
    torch.manual_seed(0)
    ffn = FeedForwardNetwork(d_model=8, d_ff=16, dropout=0.0)
    ffn.eval()
    x = torch.randn(1, 4, 8)
    out = ffn(x)

    # Changing one position should not affect other positions in eval mode.
    x2 = x.clone()
    x2[0, 2] = torch.randn(8)
    out2 = ffn(x2)
    assert torch.allclose(out[0, 0], out2[0, 0], atol=1e-6)
    assert torch.allclose(out[0, 1], out2[0, 1], atol=1e-6)
    assert torch.allclose(out[0, 3], out2[0, 3], atol=1e-6)
    assert not torch.allclose(out[0, 2], out2[0, 2])


def test_feedforward_validation() -> None:
    ffn = FeedForwardNetwork(d_model=8, d_ff=16)
    with pytest.raises(ValueError, match="shape"):
        ffn(torch.randn(2, 8))
    with pytest.raises(ValueError, match="shape"):
        ffn(torch.randn(2, 3, 7))
