"""Tests for token and positional embeddings."""

import torch
import pytest

from novellm.model import PositionalEmbedding, TokenEmbedding


def test_token_embedding_shape_and_gradient() -> None:
    embedding = TokenEmbedding(vocab_size=32, d_model=16)
    token_ids = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)
    out = embedding(token_ids)
    assert out.shape == (2, 3, 16)
    out.sum().backward()
    assert embedding.weight.grad is not None
    assert embedding.weight.grad.shape == (32, 16)
    assert torch.count_nonzero(embedding.weight.grad) > 0


def test_token_embedding_validates_ids() -> None:
    embedding = TokenEmbedding(vocab_size=8, d_model=4)
    with pytest.raises(ValueError, match=r"\[0, 8\)"):
        embedding(torch.tensor([[0, 9]]))
    with pytest.raises(ValueError, match=r"\[0, 8\)"):
        embedding(torch.tensor([[-1, 0]]))
    with pytest.raises(TypeError, match="integer dtype"):
        embedding(torch.tensor([[0.0, 1.0]]))
    with pytest.raises(ValueError, match="shape"):
        embedding(torch.tensor([1, 2, 3]))


def test_token_embedding_padding_index_stays_zero() -> None:
    embedding = TokenEmbedding(vocab_size=16, d_model=8, padding_idx=3)
    before = embedding.weight.detach().clone()
    token_ids = torch.tensor([[3, 1, 3]])
    out = embedding(token_ids)
    assert torch.allclose(out[0, 0], torch.zeros(8))
    assert torch.allclose(out[0, 2], torch.zeros(8))
    out.sum().backward()
    assert embedding.weight.grad is not None
    assert torch.allclose(embedding.weight.grad[3], torch.zeros(8))
    # Non-padding rows can move.
    embedding.weight.data[1].add_(1.0)
    assert not torch.allclose(embedding.weight.data[1], before[1])


def test_positional_embedding_shape_and_batch_alignment() -> None:
    positions = PositionalEmbedding(max_seq_len=8, d_model=16)
    token_embeddings = torch.zeros((2, 5, 16))
    out = positions(token_embeddings)
    assert out.shape == (2, 5, 16)
    assert torch.allclose(out[0], out[1])
    assert torch.allclose(out[0, 0], positions.weight[0])
    assert torch.allclose(out[0, 4], positions.weight[4])


def test_positional_embedding_gradients_and_length_validation() -> None:
    positions = PositionalEmbedding(max_seq_len=4, d_model=6)
    out = positions(torch.zeros((1, 3, 6)))
    out.sum().backward()
    assert positions.weight.grad is not None
    assert torch.count_nonzero(positions.weight.grad[:3]) > 0
    assert torch.allclose(positions.weight.grad[3], torch.zeros(6))

    with pytest.raises(ValueError, match="max_seq_len"):
        positions(torch.zeros((1, 5, 6)))
    with pytest.raises(ValueError, match="d_model"):
        positions(torch.zeros((1, 2, 5)))
