"""Tests for the assembled decoder-only NovelLM language model."""

import torch
import pytest

from novellm.model import NovelLM, TransformerBlock, TransformerConfig


def small_config(**overrides) -> TransformerConfig:
    values = dict(
        vocab_size=32,
        d_model=16,
        n_heads=4,
        d_ff=32,
        n_layers=2,
        max_seq_len=8,
        dropout=0.0,
        layer_norm_eps=1e-5,
        pad_token_id=0,
    )
    values.update(overrides)
    return TransformerConfig(**values)


def token_ids(batch_size: int, seq_len: int, vocab_size: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab_size, (batch_size, seq_len), generator=generator)


def hidden_states(model: NovelLM, ids: torch.Tensor, mask: torch.Tensor):
    """Return the embedding output followed by each block output."""
    token_embeddings = model.token_embedding(ids)
    hidden = model.embedding_dropout(
        token_embeddings + model.positional_embedding(token_embeddings)
    )
    states = [hidden]
    for block in model.blocks:
        hidden, _, _ = block(hidden, attention_mask=mask)
        states.append(hidden)
    return states


def test_model_builds_configured_number_of_blocks() -> None:
    for n_layers in (1, 2, 3, 5):
        config = small_config(n_layers=n_layers)
        model = NovelLM(config)
        assert model.n_layers == n_layers
        assert len(model.blocks) == n_layers
        for block in model.blocks:
            assert isinstance(block, TransformerBlock)
            assert block.config is config
            assert block.self_attention.d_model == config.d_model
            assert block.self_attention.n_heads == config.n_heads
            assert block.feed_forward.d_model == config.d_model
            assert block.feed_forward.d_ff == config.d_ff


def test_forward_returns_raw_logits_with_expected_shape() -> None:
    config = small_config()
    model = NovelLM(config).eval()
    ids = token_ids(3, 5, config.vocab_size)
    logits = model(ids)

    assert logits.shape == (3, 5, config.vocab_size)
    assert logits.dtype == torch.float32
    assert logits.device == ids.device
    assert torch.isfinite(logits).all()
    # The projection is linear: raw scores are not softmax probabilities.
    assert float(logits.min()) < 0.0
    assert not torch.allclose(
        logits.exp().sum(dim=-1), torch.ones(3, 5), atol=1e-4
    )


def test_forward_handles_sequence_length_one() -> None:
    config = small_config()
    model = NovelLM(config).eval()
    logits = model(torch.tensor([[7], [11]]))
    assert logits.shape == (2, 1, config.vocab_size)
    assert torch.isfinite(logits).all()


def test_forward_handles_maximum_sequence_length() -> None:
    config = small_config(max_seq_len=6)
    model = NovelLM(config).eval()
    ids = token_ids(2, 6, config.vocab_size)
    assert model(ids).shape == (2, 6, config.vocab_size)
    with pytest.raises(ValueError, match="max_seq_len"):
        model(token_ids(2, 7, config.vocab_size))


def test_forward_validates_token_ids_and_input_dimensions() -> None:
    config = small_config(vocab_size=8, pad_token_id=0)
    model = NovelLM(config).eval()
    with pytest.raises(ValueError, match=r"\[0, 8\)"):
        model(torch.tensor([[0, 8]]))
    with pytest.raises(ValueError, match=r"\[0, 8\)"):
        model(torch.tensor([[-1, 0]]))
    with pytest.raises(TypeError, match="integer dtype"):
        model(torch.tensor([[1.0, 2.0]]))
    with pytest.raises(ValueError, match="shape"):
        model(torch.tensor([1, 2, 3]))
    with pytest.raises(ValueError, match="shape"):
        model(torch.zeros((1, 2, 3), dtype=torch.long))


def test_forward_validates_attention_mask_shape() -> None:
    config = small_config()
    model = NovelLM(config).eval()
    ids = token_ids(2, 4, config.vocab_size)
    with pytest.raises(ValueError, match="attention_mask"):
        model(ids, attention_mask=torch.ones(2, 3, dtype=torch.long))
    with pytest.raises(TypeError, match="attention_mask"):
        model(ids, attention_mask=[[1, 1, 1, 1], [1, 1, 1, 1]])


def test_constructor_rejects_invalid_arguments() -> None:
    with pytest.raises(TypeError, match="TransformerConfig"):
        NovelLM({"vocab_size": 32})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="tie_weights"):
        NovelLM(small_config(), tie_weights=1)  # type: ignore[arg-type]


def test_manual_assembly_matches_model_forward() -> None:
    torch.manual_seed(0)
    config = small_config()
    model = NovelLM(config).eval()
    ids = token_ids(2, 5, config.vocab_size)
    mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]])

    states = hidden_states(model, ids, mask)
    reference = model.vocabulary_projection(model.final_norm(states[-1]))
    assert torch.allclose(model(ids, attention_mask=mask), reference, atol=1e-6)
    for state in states:
        assert state.shape == (2, 5, config.d_model)


def test_eval_disables_dropout_and_train_enables_it() -> None:
    config = small_config(dropout=0.5)
    model = NovelLM(config)
    ids = token_ids(1, 4, config.vocab_size)

    model.eval()
    first = model(ids)
    second = model(ids)
    assert torch.allclose(first, second)

    model.train()
    third = model(ids)
    fourth = model(ids)
    assert not torch.allclose(third, fourth)


def test_gradients_propagate_to_every_parameter() -> None:
    torch.manual_seed(0)
    config = small_config()
    model = NovelLM(config).eval()
    ids = token_ids(2, 5, config.vocab_size)
    logits = model(ids)
    logits.pow(2).mean().backward()

    seen = set()
    for name, parameter in model.named_parameters():
        seen.add(name)
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name
    assert "token_embedding.weight" in seen
    # Tied weights must appear once, not twice.
    assert "vocabulary_projection.weight" not in seen


def test_weight_tying_shares_one_parameter() -> None:
    config = small_config()
    tied = NovelLM(config, tie_weights=True)
    assert tied.vocabulary_projection.weight is tied.token_embedding.weight

    ids = token_ids(1, 4, config.vocab_size)
    tied(ids).sum().backward()
    assert tied.token_embedding.weight.grad is not None
    assert torch.isfinite(tied.token_embedding.weight.grad).all()

    untied = NovelLM(config, tie_weights=False)
    assert untied.vocabulary_projection.weight is not untied.token_embedding.weight
    untied(ids).sum().backward()
    assert untied.token_embedding.weight.grad is not None
    assert untied.vocabulary_projection.weight.grad is not None


def test_parameter_summary_unique_counts_are_consistent() -> None:
    for tie_weights in (True, False):
        model = NovelLM(small_config(n_layers=3), tie_weights=tie_weights)
        summary = model.parameter_summary()
        expected = (
            summary["token_embedding_parameters"]
            + summary["positional_embedding_parameters"]
            + sum(summary["per_layer_attention_parameters"])
            + sum(summary["per_layer_feedforward_parameters"])
            + sum(summary["per_layer_normalization_parameters"])
            + summary["final_normalization_parameters"]
            + summary["vocabulary_projection_parameters"]
            - summary["shared_parameters"]
        )
        assert summary["total_unique_parameters"] == expected
        assert summary["trainable_parameters"] == summary["total_unique_parameters"]
        assert len(summary["per_layer_attention_parameters"]) == 3
        assert len(summary["per_layer_feedforward_parameters"]) == 3
        assert summary["tied_embeddings"] is tie_weights
        assert summary["shared_parameters"] == (
            summary["token_embedding_parameters"] if tie_weights else 0
        )


def test_parameter_summary_reports_default_model_count() -> None:
    model = NovelLM(TransformerConfig.for_novellm_bpe_2048())
    summary = model.parameter_summary()
    assert summary["n_layers"] == 2
    assert summary["total_unique_parameters"] == 677_376
    assert summary["trainable_parameters"] == 677_376
    assert summary["token_embedding_parameters"] == 2048 * 128
    assert summary["positional_embedding_parameters"] == 128 * 128
    assert summary["per_layer_attention_parameters"] == [66_048, 66_048]
    assert summary["per_layer_feedforward_parameters"] == [131_712, 131_712]
    assert summary["normalization_parameters"] == 2 * 512 + 256
    assert summary["vocabulary_projection_parameters"] == 2048 * 128 + 2048
    assert summary["shared_parameters"] == 2048 * 128


def test_full_model_is_causal_across_layers() -> None:
    torch.manual_seed(0)
    config = small_config(n_layers=3, max_seq_len=10)
    model = NovelLM(config).eval()
    ids = token_ids(2, 8, config.vocab_size, seed=1)
    mask = torch.ones_like(ids)

    base_logits = model(ids, mask)

    changed = ids.clone()
    changed[:, 5:] = (changed[:, 5:] + 7) % config.vocab_size
    changed_logits = model(changed, mask)

    # Positions before the first changed token cannot see the future.
    for position in range(5):
        assert torch.allclose(
            base_logits[:, position],
            changed_logits[:, position],
            atol=1e-6,
        ), position
    assert not torch.allclose(base_logits[:, 5:], changed_logits[:, 5:])


def test_every_transformer_layer_preserves_causality() -> None:
    torch.manual_seed(0)
    config = small_config(n_layers=3, max_seq_len=10)
    model = NovelLM(config).eval()
    ids = token_ids(1, 7, config.vocab_size, seed=3)
    mask = torch.ones_like(ids)

    changed = ids.clone()
    changed[:, -1] = (changed[:, -1] + 11) % config.vocab_size

    base_states = hidden_states(model, ids, mask)
    changed_states = hidden_states(model, changed, mask)

    for layer, (base, perturbed) in enumerate(zip(base_states, changed_states)):
        assert torch.allclose(base[:, :-1], perturbed[:, :-1], atol=1e-6), layer


def test_padding_cannot_be_attended_to_as_a_key() -> None:
    torch.manual_seed(0)
    config = small_config(n_layers=2)
    model = NovelLM(config).eval()
    ids = torch.tensor([[1, 2, 3, 0, 0], [4, 5, 0, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]])

    token_embeddings = model.token_embedding(ids)
    hidden = token_embeddings + model.positional_embedding(token_embeddings)
    for layer, block in enumerate(model.blocks):
        hidden, weights, _ = block(hidden, attention_mask=mask, return_attention=True)
        assert weights is not None
        for row in range(ids.shape[0]):
            padding = (mask[row] == 0).nonzero(as_tuple=False).flatten()
            if padding.numel():
                assert torch.allclose(
                    weights[row, :, :, padding],
                    torch.zeros(
                        config.n_heads, ids.shape[1], padding.numel()
                    ),
                    atol=1e-6,
                ), (layer, row)

    # Changing tokens that stay masked must not affect real-position logits.
    changed_ids = ids.clone()
    changed_ids[0, 3:] = torch.tensor([9, 10])
    changed_ids[1, 2:] = torch.tensor([11, 12, 13])
    base_logits = model(ids, mask)
    changed_logits = model(changed_ids, mask)
    real = mask.bool()
    assert torch.allclose(base_logits[real], changed_logits[real], atol=1e-6)


def test_fully_masked_rows_produce_finite_logits() -> None:
    config = small_config()
    model = NovelLM(config).eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    logits = model(ids, attention_mask=torch.zeros_like(ids))
    assert torch.isfinite(logits).all()


def test_forward_with_kv_cache_matches_full_forward() -> None:
    torch.manual_seed(0)
    model = NovelLM(small_config()).eval()
    ids = torch.tensor([[3, 7, 2, 5]])
    full_logits = model(ids)
    cached_logits, past = model.forward_with_kv_cache(ids, None, position_offset=0)
    assert torch.allclose(full_logits, cached_logits, atol=1e-6)

    incremental_logits, _ = model.forward_with_kv_cache(
        ids[:, -1:],
        past,
        position_offset=ids.shape[1],
    )
    extended = torch.cat([ids, ids[:, -1:]], dim=1)
    assert torch.allclose(
        model(extended)[:, -1, :],
        incremental_logits[:, -1, :],
        atol=1e-6,
    )


def test_fully_masked_rows_backward_produces_finite_gradients() -> None:
    """Regression: fully masked attention rows must not poison model backward."""
    torch.manual_seed(0)
    config = small_config()
    model = NovelLM(config)
    ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    logits = model(ids, attention_mask=torch.zeros_like(ids))
    assert torch.isfinite(logits).all()
    logits.pow(2).sum().backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
