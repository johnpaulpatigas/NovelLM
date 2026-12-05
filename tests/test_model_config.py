"""Tests for the M3.2 Transformer configuration."""

import pytest

from novellm.model import TransformerConfig


def test_default_novellm_config_is_conservative_and_bpe_2048() -> None:
    config = TransformerConfig.for_novellm_bpe_2048()
    assert config.vocab_size == 2048
    assert config.d_model == 128
    assert config.n_heads == 4
    assert config.head_dim == 32
    assert config.d_ff == 512
    assert config.n_layers == 2
    assert config.max_seq_len == 128
    assert config.dropout == 0.1
    assert config.layer_norm_eps == 1e-5
    assert config.pad_token_id == 256
    assert config.causal is True


def test_default_config_rejects_non_bpe_2048_vocab() -> None:
    with pytest.raises(ValueError, match="vocab_size=2048"):
        TransformerConfig.for_novellm_bpe_2048(vocab_size=512)


def test_config_allows_small_test_dimensions() -> None:
    config = TransformerConfig(
        vocab_size=32,
        d_model=16,
        n_heads=4,
        d_ff=32,
        n_layers=3,
        max_seq_len=8,
        dropout=0.0,
        layer_norm_eps=1e-6,
        pad_token_id=0,
    )
    assert config.head_dim == 4
    assert config.n_layers == 3
    assert config.to_dict()["vocab_size"] == 32
    assert config.to_dict()["n_layers"] == 3


def test_default_config_allows_layer_override() -> None:
    config = TransformerConfig.for_novellm_bpe_2048(n_layers=4)
    assert config.n_layers == 4
    assert config.vocab_size == 2048


@pytest.mark.parametrize("n_layers", [0, -1, 1.5, True])
def test_config_rejects_invalid_layer_counts(n_layers) -> None:
    with pytest.raises(ValueError, match="n_layers"):
        TransformerConfig(
            vocab_size=32,
            d_model=16,
            n_heads=4,
            d_ff=32,
            n_layers=n_layers,
            max_seq_len=8,
            dropout=0.0,
            pad_token_id=0,
        )


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"vocab_size": 0}, "vocab_size"),
        ({"d_model": 0}, "d_model"),
        ({"n_heads": 0}, "n_heads"),
        ({"d_ff": 0}, "d_ff"),
        ({"n_layers": 0}, "n_layers"),
        ({"max_seq_len": 0}, "max_seq_len"),
        ({"pad_token_id": -1}, "pad_token_id"),
        ({"d_model": 15, "n_heads": 4}, "divisible"),
        ({"dropout": -0.1}, "dropout"),
        ({"dropout": 1.0}, "dropout"),
        ({"dropout": float("nan")}, "dropout"),
        ({"layer_norm_eps": 0.0}, "layer_norm_eps"),
        ({"layer_norm_eps": float("inf")}, "layer_norm_eps"),
        ({"pad_token_id": 2048, "vocab_size": 2048}, "pad_token_id"),
    ],
)
def test_config_validation(kwargs: dict, message: str) -> None:
    values = dict(
        vocab_size=32,
        d_model=16,
        n_heads=4,
        d_ff=32,
        max_seq_len=8,
        dropout=0.0,
        layer_norm_eps=1e-5,
        pad_token_id=0,
    )
    values.update(kwargs)
    with pytest.raises(ValueError, match=message):
        TransformerConfig(**values)
