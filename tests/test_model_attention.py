"""Tests for causal self-attention and multi-head attention."""

import torch
import pytest

from novellm.model.attention import (
    CausalSelfAttention,
    MultiHeadCausalSelfAttention,
    create_causal_mask,
)


def test_causal_mask_blocks_future_positions() -> None:
    mask = create_causal_mask(4)
    assert mask.shape == (1, 1, 4, 4)
    expected = torch.tensor(
        [
            [1, 0, 0, 0],
            [1, 1, 0, 0],
            [1, 1, 1, 0],
            [1, 1, 1, 1],
        ],
        dtype=torch.bool,
    )
    assert torch.equal(mask[0, 0], expected)


def test_scaled_dot_product_attention_is_causal() -> None:
    torch.manual_seed(0)
    attn = CausalSelfAttention(dropout=0.0)
    x = torch.randn(2, 5, 8)
    out, weights = attn(x, x, x, return_attention=True)
    assert out.shape == (2, 5, 8)
    assert weights is not None
    assert weights.shape == (2, 5, 5)

    # No future attention.
    future = torch.triu(torch.ones(5, 5, dtype=torch.bool), diagonal=1)
    assert torch.allclose(weights[:, future], torch.zeros_like(weights[:, future]), atol=1e-7)
    # Rows sum to 1.
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 5), atol=1e-6)


def test_future_token_changes_do_not_affect_past_outputs() -> None:
    torch.manual_seed(0)
    attn = CausalSelfAttention(dropout=0.0)
    q = torch.randn(1, 4, 6)
    k = q.clone()
    v = q.clone()
    out1, _ = attn(q, k, v)

    k2 = k.clone()
    v2 = v.clone()
    k2[:, -1] = torch.randn(1, 6) * 10
    v2[:, -1] = torch.randn(1, 6) * 10
    out2, _ = attn(q, k2, v2)

    # First 3 positions cannot see position 3 (0-based last).
    assert torch.allclose(out1[:, :3], out2[:, :3], atol=1e-6)
    # Last position can see changed last token.
    assert not torch.allclose(out1[:, 3], out2[:, 3])


def test_attention_key_padding_mask_excludes_padded_keys() -> None:
    torch.manual_seed(0)
    attn = CausalSelfAttention(dropout=0.0)
    x = torch.randn(1, 4, 8)
    # last token is padding in key positions
    key_padding = torch.tensor([[1, 1, 1, 0]])
    _, weights = attn(x, x, x, attention_mask=key_padding, return_attention=True)
    assert weights is not None
    assert torch.allclose(weights[:, :, 3], torch.zeros(1, 4), atol=1e-7)
    # Each non-all-masked row still sums to 1.
    assert torch.allclose(weights.sum(dim=-1), torch.ones(1, 4), atol=1e-6)


def test_attention_gradients_flow() -> None:
    torch.manual_seed(0)
    attn = CausalSelfAttention(dropout=0.0)
    x = torch.randn(2, 4, 8, requires_grad=True)
    out, _ = attn(x, x, x)
    out.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0


def test_attention_numerical_stability_with_large_values() -> None:
    attn = CausalSelfAttention(dropout=0.0)
    x = torch.ones(1, 3, 4) * 1000.0
    out, weights = attn(x, x, x, return_attention=True)
    assert torch.isfinite(out).all()
    assert weights is not None
    assert torch.isfinite(weights).all()
    assert torch.allclose(weights.sum(dim=-1), torch.ones(1, 3), atol=1e-5)


def test_multi_head_attention_shape_and_causality() -> None:
    torch.manual_seed(0)
    mha = MultiHeadCausalSelfAttention(d_model=16, n_heads=4, dropout=0.0)
    x = torch.randn(2, 6, 16)
    out, weights = mha(x, return_attention=True)
    assert out.shape == (2, 6, 16)
    assert weights is not None
    assert weights.shape == (2, 4, 6, 6)
    future = torch.triu(torch.ones(6, 6, dtype=torch.bool), diagonal=1)
    assert torch.allclose(weights[:, :, future], torch.zeros_like(weights[:, :, future]), atol=1e-7)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 4, 6), atol=1e-5)


def test_multi_head_attention_key_padding_mask() -> None:
    torch.manual_seed(0)
    mha = MultiHeadCausalSelfAttention(d_model=16, n_heads=4, dropout=0.0)
    x = torch.randn(2, 5, 16)
    key_padding = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]])
    _, weights = mha(x, attention_mask=key_padding, return_attention=True)
    assert weights is not None
    assert torch.allclose(weights[0, :, :, 3:], torch.zeros(4, 5, 2), atol=1e-7)
    assert torch.allclose(weights[1, :, :, 2:], torch.zeros(4, 5, 3), atol=1e-7)


def test_multi_head_attention_validates_head_divisibility() -> None:
    with pytest.raises(ValueError, match="divisible"):
        MultiHeadCausalSelfAttention(d_model=15, n_heads=4)


def test_multi_head_attention_gradients() -> None:
    torch.manual_seed(0)
    mha = MultiHeadCausalSelfAttention(d_model=12, n_heads=3, dropout=0.0)
    x = torch.randn(2, 4, 12, requires_grad=True)
    out, _ = mha(x)
    out.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    for name, param in mha.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
