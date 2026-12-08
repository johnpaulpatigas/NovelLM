"""Tests for the Pre-LN decoder-only Transformer block."""

import torch
import pytest

from novellm.model import TransformerBlock, TransformerConfig


def test_transformer_block_preserves_shape() -> None:
    config = TransformerConfig(vocab_size=32, d_model=16, n_heads=4, d_ff=32, max_seq_len=8, pad_token_id=0)
    block = TransformerBlock(config)
    x = torch.randn(2, 5, 16)
    out, weights, _ = block(x, return_attention=True)
    assert out.shape == (2, 5, 16)
    assert weights is not None
    assert weights.shape == (2, 4, 5, 5)


def test_transformer_block_is_causal() -> None:
    torch.manual_seed(0)
    block = TransformerBlock(d_model=16, n_heads=4, d_ff=32, dropout=0.0)
    block.eval()
    x = torch.randn(1, 4, 16)
    out1, _, _ = block(x)

    x2 = x.clone()
    x2[:, -1] = torch.randn(1, 16) * 20
    out2, _, _ = block(x2)

    # Future token should not affect earlier positions.
    assert torch.allclose(out1[:, :3], out2[:, :3], atol=1e-5)
    assert not torch.allclose(out1[:, -1], out2[:, -1])


def test_transformer_block_residual_paths_and_gradients() -> None:
    torch.manual_seed(0)
    block = TransformerBlock(d_model=12, n_heads=3, d_ff=24, dropout=0.0)
    x = torch.randn(2, 4, 12, requires_grad=True)
    out, _, _ = block(x)
    loss = out.pow(2).mean()
    loss.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    # Residual path should give non-zero gradient to input.
    assert x.grad.abs().sum() > 0
    for name, param in block.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name


def test_transformer_block_accepts_padding_mask() -> None:
    torch.manual_seed(0)
    block = TransformerBlock(d_model=16, n_heads=4, d_ff=32, dropout=0.0)
    block.eval()
    x = torch.randn(2, 5, 16)
    attention_mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]])
    out, weights, _ = block(x, attention_mask=attention_mask, return_attention=True)
    assert out.shape == (2, 5, 16)
    assert weights is not None
    # padded key positions should receive no attention
    assert torch.allclose(weights[0, :, :, 3:], torch.zeros(4, 5, 2), atol=1e-6)
    assert torch.allclose(weights[1, :, :, 4:], torch.zeros(4, 5, 1), atol=1e-6)


def test_transformer_block_dropout_modes() -> None:
    torch.manual_seed(0)
    block = TransformerBlock(d_model=16, n_heads=4, d_ff=32, dropout=0.5)
    x = torch.randn(1, 4, 16)
    block.train()
    a, _, _ = block(x)
    b, _, _ = block(x)
    assert not torch.allclose(a, b)

    block.eval()
    c, _, _ = block(x)
    d, _, _ = block(x)
    assert torch.allclose(c, d)
