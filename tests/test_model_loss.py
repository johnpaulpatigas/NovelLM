"""Tests for the masked causal next-token loss helper."""

import torch
import pytest
from torch.nn import functional as F

from novellm.model import NovelLM, TransformerConfig, causal_language_model_loss


def small_config(**overrides) -> TransformerConfig:
    values = dict(
        vocab_size=16,
        d_model=16,
        n_heads=4,
        d_ff=32,
        n_layers=2,
        max_seq_len=8,
        dropout=0.0,
        pad_token_id=0,
    )
    values.update(overrides)
    return TransformerConfig(**values)


def peaked_logits(targets: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Return logits that strongly prefer the supplied per-position targets."""
    logits = torch.full(
        (targets.shape[0], targets.shape[1], vocab_size), -10.0, dtype=torch.float32
    )
    for batch in range(targets.shape[0]):
        for position in range(targets.shape[1]):
            logits[batch, position, int(targets[batch, position])] = 10.0
    return logits


def reference_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor = None,
) -> torch.Tensor:
    vocab_size = logits.shape[-1]
    per_position = F.cross_entropy(
        logits.reshape(-1, vocab_size),
        targets.reshape(-1),
        reduction="none",
    ).reshape(targets.shape)
    if mask is None:
        return per_position.mean()
    selected = per_position[mask.bool()]
    return selected.mean()


def test_one_token_shift_aligns_logits_with_next_tokens() -> None:
    raw_tokens = torch.tensor([[1, 2, 3, 4]])
    model_inputs = raw_tokens[:, :-1]
    target_ids = raw_tokens[:, 1:]
    logits = peaked_logits(target_ids, vocab_size=5)

    loss = causal_language_model_loss(logits, target_ids)
    assert float(loss) < 1e-4

    # Comparing against the current token at the same position is the classic
    # double-shift / no-shift bug and must produce a much larger loss.
    wrong = causal_language_model_loss(logits, model_inputs)
    assert float(wrong) > 5.0


def test_loss_matches_manual_cross_entropy_without_mask() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 4, 7)
    targets = torch.randint(0, 7, (2, 4))
    loss = causal_language_model_loss(logits, targets)
    assert torch.allclose(loss, reference_loss(logits, targets), atol=1e-6)


def test_loss_matches_manual_cross_entropy_with_mask() -> None:
    torch.manual_seed(0)
    logits = torch.randn(3, 5, 9)
    targets = torch.randint(0, 9, (3, 5))
    mask = torch.tensor(
        [
            [1, 1, 1, 0, 0],
            [1, 0, 1, 0, 1],
            [0, 0, 0, 0, 0],
        ]
    )
    # Make the empty row non-empty for this aggregation test.
    mask[2, 2] = 1
    loss = causal_language_model_loss(logits, targets, mask)
    assert torch.allclose(loss, reference_loss(logits, targets, mask), atol=1e-6)


def test_loss_mask_excludes_invalid_positions() -> None:
    targets = torch.tensor([[1, 2, 3]])
    logits = peaked_logits(targets, vocab_size=4)
    logits[0, 0, 1] = -10.0  # deliberately wrong at position 0
    logits[0, 0, 0] = 10.0

    keep_bad = causal_language_model_loss(
        logits, targets, torch.tensor([[1, 1, 1]])
    )
    keep_good = causal_language_model_loss(
        logits, targets, torch.tensor([[0, 1, 1]])
    )
    assert float(keep_bad) > 1.0
    assert float(keep_good) < 1e-4


def test_padding_targets_do_not_contribute() -> None:
    targets = torch.tensor([[1, 2, 0, 0], [3, 4, 0, 0]])
    logits = peaked_logits(targets, vocab_size=8)
    # Make padded positions strongly favor a non-target token so they would
    # dominate the mean if the mask were ignored.
    padded = targets == 0
    logits[padded] = -10.0
    padded_rows = logits[padded]
    padded_rows[:, 7] = 10.0
    logits[padded] = padded_rows

    loss_mask = torch.tensor([[1, 1, 0, 0], [1, 1, 0, 0]])
    masked = causal_language_model_loss(logits, targets, loss_mask)
    unmasked = causal_language_model_loss(logits, targets)
    assert float(masked) < 1e-4
    assert float(unmasked) > 5.0


def test_empty_loss_mask_raises_instead_of_returning_nan() -> None:
    logits = torch.randn(1, 3, 5)
    targets = torch.randint(0, 5, (1, 3))
    with pytest.raises(ValueError, match="no valid target positions"):
        causal_language_model_loss(logits, targets, torch.zeros(1, 3, dtype=torch.long))


def test_loss_is_finite_and_backpropagates_through_model() -> None:
    torch.manual_seed(0)
    config = small_config()
    model = NovelLM(config).eval()
    ids = torch.randint(0, config.vocab_size, (2, 5))
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    targets = torch.randint(0, config.vocab_size, (2, 5))

    loss = causal_language_model_loss(model(ids, attention_mask=mask), targets, mask)
    assert torch.isfinite(loss)
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_loss_accepts_boolean_and_float_masks() -> None:
    logits = torch.randn(1, 3, 4)
    targets = torch.randint(0, 4, (1, 3))
    boolean = causal_language_model_loss(
        logits, targets, torch.tensor([[True, False, True]])
    )
    as_float = causal_language_model_loss(
        logits, targets, torch.tensor([[1.0, 0.0, 1.0]])
    )
    assert torch.allclose(boolean, as_float)


def test_loss_rejects_invalid_inputs() -> None:
    logits = torch.randn(2, 3, 5)
    targets = torch.randint(0, 5, (2, 3))

    with pytest.raises(TypeError, match="logits"):
        causal_language_model_loss([[0.0]], targets)
    with pytest.raises(ValueError, match="logits must have shape"):
        causal_language_model_loss(torch.randn(2, 5), targets)
    with pytest.raises(TypeError, match="floating-point"):
        causal_language_model_loss(torch.zeros(2, 3, 5, dtype=torch.long), targets)
    with pytest.raises(ValueError, match="target_ids must have shape"):
        causal_language_model_loss(logits, targets.flatten())
    with pytest.raises(TypeError, match="integer dtype"):
        causal_language_model_loss(logits, targets.to(torch.float32))
    with pytest.raises(ValueError, match="target_ids must match"):
        causal_language_model_loss(logits, targets[:, :2])
    with pytest.raises(ValueError, match=r"target_ids must be in \[0, 5\)"):
        causal_language_model_loss(logits, torch.full_like(targets, 5))
    with pytest.raises(ValueError, match="loss_mask must have shape"):
        causal_language_model_loss(logits, targets, torch.ones(2, 2, dtype=torch.long))
    with pytest.raises(TypeError, match="loss_mask"):
        causal_language_model_loss(logits, targets, [[1, 1, 1]])
    with pytest.raises(ValueError, match="empty dimensions"):
        causal_language_model_loss(
            torch.zeros(1, 0, 5), torch.zeros(1, 0, dtype=torch.long)
        )
