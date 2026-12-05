"""Integration tests: M3.2 blocks consume M3.1 dataset batches."""

from pathlib import Path

import pytest
import torch

from novellm.dataset import dataset_batches, prepare_dataset
from novellm.model import (
    FeedForwardNetwork,
    LayerNorm,
    MultiHeadCausalSelfAttention,
    PositionalEmbedding,
    TokenEmbedding,
    TransformerBlock,
    TransformerConfig,
)


@pytest.fixture
def prepared_dataset(synthetic_corpus: Path, synthetic_tokenizer_path: Path):
    return prepare_dataset(synthetic_corpus, synthetic_tokenizer_path, context_length=16)


def test_blocks_accept_real_dataset_batch(prepared_dataset) -> None:
    batch = next(dataset_batches(prepared_dataset, "train", batch_size=4, seed=17, shuffle=False))
    tensors = batch.to_torch("cpu")
    config = TransformerConfig(
        vocab_size=prepared_dataset.tokenizer.vocab_size,
        d_model=32,
        n_heads=4,
        d_ff=64,
        max_seq_len=prepared_dataset.config.context_length,
        dropout=0.0,
        pad_token_id=prepared_dataset.pad_token_id,
    )

    token_embed = TokenEmbedding(config.vocab_size, config.d_model, padding_idx=config.pad_token_id)
    pos_embed = PositionalEmbedding(config.max_seq_len, config.d_model)
    block = TransformerBlock(config)

    x = token_embed(tensors["input_ids"]) + pos_embed(token_embed(tensors["input_ids"]))
    out, weights = block(x, attention_mask=tensors["attention_mask"], return_attention=True)

    assert out.shape == (batch.batch_size, batch.width, config.d_model)
    assert weights is not None
    assert torch.isfinite(out).all()
    assert torch.isfinite(weights).all()

    # Padded key positions must never receive attention.
    for row in range(batch.batch_size):
        for key in range(batch.width):
            if int(tensors["attention_mask"][row, key].item()) == 0:
                assert torch.allclose(
                    weights[row, :, :, key],
                    torch.zeros(config.n_heads, batch.width),
                    atol=1e-6,
                )


def test_dataset_batch_masks_are_distinct(prepared_dataset) -> None:
    # Find a padded batch to prove attention/loss masks are carried separately.
    padded = None
    for batch in dataset_batches(prepared_dataset, "train", batch_size=4, seed=17, shuffle=True):
        if batch.padded:
            padded = batch
            break
    if padded is None:
        pytest.skip("No padded batch produced by synthetic fixture")

    tensors = padded.to_torch("cpu")
    # Same shape and same values in this pipeline for right-padding, but they
    # are exposed as separate fields because their semantics differ.
    assert tensors["attention_mask"].shape == tensors["loss_mask"].shape
    assert torch.equal(tensors["attention_mask"], tensors["loss_mask"])
    assert (tensors["attention_mask"] == 0).any()

    # Attention should use attention_mask; loss would use loss_mask.
    config = TransformerConfig(
        vocab_size=prepared_dataset.tokenizer.vocab_size,
        d_model=16,
        n_heads=4,
        d_ff=32,
        max_seq_len=prepared_dataset.config.context_length,
        dropout=0.0,
        pad_token_id=prepared_dataset.pad_token_id,
    )
    block = TransformerBlock(config)
    x = torch.randn(padded.batch_size, padded.width, 16)
    out, _ = block(x, attention_mask=tensors["attention_mask"])
    assert torch.isfinite(out).all()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_blocks_run_on_mps_when_available(prepared_dataset) -> None:
    batch = next(dataset_batches(prepared_dataset, "train", batch_size=2, seed=17, shuffle=False))
    tensors = batch.to_torch("mps")
    config = TransformerConfig(
        vocab_size=prepared_dataset.tokenizer.vocab_size,
        d_model=16,
        n_heads=4,
        d_ff=32,
        max_seq_len=prepared_dataset.config.context_length,
        dropout=0.0,
        pad_token_id=prepared_dataset.pad_token_id,
    )
    model = TransformerBlock(config).to("mps")
    x = torch.randn(batch.batch_size, batch.width, 16, device="mps")
    out, _ = model(x, attention_mask=tensors["attention_mask"])
    assert out.device.type == "mps"
    assert torch.isfinite(out).all()
