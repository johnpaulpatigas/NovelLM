"""Integration tests: M3.2 blocks consume M3.1 dataset batches."""

from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from novellm.dataset import dataset_batches, prepare_dataset
from novellm.model import (
    FeedForwardNetwork,
    LayerNorm,
    MultiHeadCausalSelfAttention,
    NovelLM,
    PositionalEmbedding,
    TokenEmbedding,
    TransformerBlock,
    TransformerConfig,
    causal_language_model_loss,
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
    out, weights, _ = block(x, attention_mask=tensors["attention_mask"], return_attention=True)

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
    out, _, _ = block(x, attention_mask=tensors["attention_mask"])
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
    out, _, _ = model(x, attention_mask=tensors["attention_mask"])
    assert out.device.type == "mps"
    assert torch.isfinite(out).all()


def _language_model_config(prepared_dataset) -> TransformerConfig:
    return TransformerConfig(
        vocab_size=prepared_dataset.tokenizer.vocab_size,
        d_model=32,
        n_heads=4,
        d_ff=64,
        n_layers=2,
        max_seq_len=prepared_dataset.config.context_length,
        dropout=0.0,
        pad_token_id=prepared_dataset.pad_token_id,
    )


def test_language_model_consumes_real_dataset_batch(prepared_dataset) -> None:
    batch = next(
        dataset_batches(prepared_dataset, "train", batch_size=4, seed=17, shuffle=False)
    )
    tensors = batch.to_torch("cpu")
    config = _language_model_config(prepared_dataset)
    model = NovelLM(config)
    logits = model(tensors["input_ids"], attention_mask=tensors["attention_mask"])

    assert logits.shape == (batch.batch_size, batch.width, config.vocab_size)
    assert torch.isfinite(logits).all()

    loss = causal_language_model_loss(
        logits, tensors["target_ids"], tensors["loss_mask"]
    )
    assert torch.isfinite(loss)
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_language_model_loss_alignment_matches_manual_dataset_reference(
    prepared_dataset,
) -> None:
    batch = next(
        dataset_batches(prepared_dataset, "train", batch_size=4, seed=17, shuffle=False)
    )
    tensors = batch.to_torch("cpu")
    config = _language_model_config(prepared_dataset)
    model = NovelLM(config).eval()
    logits = model(tensors["input_ids"], attention_mask=tensors["attention_mask"])

    loss = causal_language_model_loss(
        logits, tensors["target_ids"], tensors["loss_mask"]
    )
    per_position = F.cross_entropy(
        logits.reshape(-1, config.vocab_size),
        tensors["target_ids"].reshape(-1),
        reduction="none",
    ).reshape(tensors["target_ids"].shape)
    expected = per_position[tensors["loss_mask"].bool()].mean()
    assert torch.allclose(loss, expected, atol=1e-6)


def test_language_model_attention_mask_isolates_dataset_padding(
    prepared_dataset,
) -> None:
    padded = None
    for batch in dataset_batches(
        prepared_dataset, "train", batch_size=4, seed=17, shuffle=True
    ):
        if batch.padded:
            padded = batch
            break
    if padded is None:
        pytest.skip("No padded batch produced by synthetic fixture")

    tensors = padded.to_torch("cpu")
    config = _language_model_config(prepared_dataset)
    model = NovelLM(config).eval()
    attention_mask = tensors["attention_mask"]
    input_ids = tensors["input_ids"].clone()

    replacement = (config.pad_token_id + 1) % config.vocab_size
    changed = input_ids.clone()
    changed[attention_mask == 0] = replacement

    base_logits = model(input_ids, attention_mask=attention_mask)
    changed_logits = model(changed, attention_mask=attention_mask)
    real = attention_mask.bool()
    assert torch.allclose(base_logits[real], changed_logits[real], atol=1e-6)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_language_model_runs_on_mps_when_available(prepared_dataset) -> None:
    batch = next(
        dataset_batches(prepared_dataset, "train", batch_size=2, seed=17, shuffle=False)
    )
    tensors = batch.to_torch("mps")
    config = _language_model_config(prepared_dataset)
    model = NovelLM(config).to("mps")

    logits = model(tensors["input_ids"], attention_mask=tensors["attention_mask"])
    assert logits.device.type == "mps"
    assert torch.isfinite(logits).all()

    loss = causal_language_model_loss(
        logits, tensors["target_ids"], tensors["loss_mask"]
    )
    assert loss.device.type == "mps"
    assert torch.isfinite(loss)
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
