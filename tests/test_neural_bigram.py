"""Architecture, data-pair, optimization, and generation tests for M1.3."""

import pytest
import torch

from novellm.data.pairs import make_next_character_pairs
from novellm.data.vocabulary import CharacterVocabulary
from novellm.generation.neural_bigram import generate_neural_text
from novellm.models.neural_bigram import NeuralBigramModel, next_character_loss
from novellm.training.neural_demo import run_optimization_demo


def test_model_initializes_with_expected_parameters() -> None:
    model = NeuralBigramModel(vocab_size=5)
    assert model.embedding.weight.shape == (5, 64)
    assert model.output_projection.weight.shape == (5, 64)
    assert model.output_projection.bias.shape == (5,)
    assert sum(parameter.numel() for parameter in model.parameters()) == 5 * 129


@pytest.mark.parametrize("vocab_size", [0, -1, True])
def test_model_rejects_invalid_vocabulary_size(vocab_size: int) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        NeuralBigramModel(vocab_size)


def test_forward_returns_batch_of_logits() -> None:
    model = NeuralBigramModel(vocab_size=7)
    logits = model(torch.tensor([0, 2, 6], dtype=torch.long))
    assert logits.shape == (3, 7)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize(
    "character_ids, error, message",
    [
        (torch.tensor([[1, 2]]), ValueError, "shape"),
        (torch.tensor([], dtype=torch.long), ValueError, "empty"),
        (torch.tensor([1.0]), TypeError, "integer"),
        (torch.tensor([-1]), ValueError, r"in \[0"),
        (torch.tensor([4]), ValueError, r"in \[0"),
    ],
)
def test_forward_rejects_invalid_inputs(
    character_ids: torch.Tensor, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        NeuralBigramModel(vocab_size=4)(character_ids)


def test_cross_entropy_returns_scalar_and_backpropagates_to_both_layers() -> None:
    model = NeuralBigramModel(vocab_size=4)
    inputs = torch.tensor([0, 1, 2, 3])
    targets = torch.tensor([1, 2, 3, 0])
    loss = next_character_loss(model(inputs), targets)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()
    assert model.embedding.weight.grad is not None
    assert model.output_projection.weight.grad is not None
    assert model.output_projection.bias.grad is not None
    assert torch.isfinite(model.embedding.weight.grad).all()
    assert torch.isfinite(model.output_projection.weight.grad).all()


@pytest.mark.parametrize(
    "logits, targets, error, message",
    [
        (torch.randn(3, 4, 1), torch.tensor([1, 2, 3]), ValueError, "Logits"),
        (torch.randn(3, 4), torch.tensor([[1, 2, 3]]), ValueError, "Targets"),
        (torch.randn(3, 4), torch.tensor([1, 2]), ValueError, "same non-empty"),
        (torch.randn(3, 4), torch.tensor([1.0, 2.0, 3.0]), TypeError, "integer"),
        (torch.randn(3, 4), torch.tensor([1, 2, 4]), ValueError, "Target IDs"),
    ],
)
def test_loss_rejects_invalid_shapes_or_targets(
    logits: torch.Tensor, targets: torch.Tensor, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        next_character_loss(logits, targets)


def test_next_character_pairs_preserve_order_and_document_boundaries() -> None:
    vocabulary = CharacterVocabulary.from_text("helloab")
    inputs, targets = make_next_character_pairs(["hello", "ab"], vocabulary)
    assert vocabulary.decode(inputs.tolist()) == "hella"
    assert vocabulary.decode(targets.tolist()) == "ellob"
    assert len(inputs) == 5


@pytest.mark.parametrize("documents", ["", [], ["", "a"], ["a"]])
def test_empty_or_short_documents_return_empty_pair_tensors(documents: object) -> None:
    vocabulary = CharacterVocabulary.from_text("abc")
    inputs, targets = make_next_character_pairs(documents, vocabulary)  # type: ignore[arg-type]
    assert inputs.dtype == torch.long
    assert targets.dtype == torch.long
    assert inputs.shape == targets.shape == (0,)


def test_pair_preparation_rejects_unknown_characters_and_non_text_documents() -> None:
    vocabulary = CharacterVocabulary.from_text("abc")
    with pytest.raises(ValueError, match="outside the vocabulary"):
        make_next_character_pairs("ax", vocabulary)
    with pytest.raises(TypeError, match="Every document must be text"):
        make_next_character_pairs(["ab", 4], vocabulary)  # type: ignore[list-item]


def test_cpu_optimization_demo_updates_parameters_and_overfits_tiny_batch() -> None:
    result = run_optimization_demo(device="cpu", steps=150, seed=17)
    assert result.device == "cpu"
    assert result.parameters_changed
    assert result.gradients_finite
    assert result.final_loss < result.initial_loss
    assert result.overfit


def test_unavailable_mps_is_rejected_without_fallback() -> None:
    if torch.backends.mps.is_available():
        pytest.skip("MPS is available on this host")
    with pytest.raises(RuntimeError, match="MPS was explicitly requested"):
        run_optimization_demo(device="mps", steps=1)


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS hardware/runtime unavailable"
)
def test_mps_optimization_demo_updates_parameters_and_overfits() -> None:
    result = run_optimization_demo(device="mps", steps=150, seed=17)
    assert result.device == "mps"
    assert result.parameters_changed
    assert result.gradients_finite
    assert result.final_loss < result.initial_loss
    assert result.overfit


def test_neural_generation_returns_valid_reproducible_text() -> None:
    torch.manual_seed(2)
    vocabulary = CharacterVocabulary.from_text("abca")
    model = NeuralBigramModel(vocabulary.size)
    first = generate_neural_text(model, vocabulary, "a", 40, temperature=0.8, seed=27)
    second = generate_neural_text(model, vocabulary, "a", 40, temperature=0.8, seed=27)
    assert len(first) == 40
    assert first[0] == "a"
    assert set(first).issubset(vocabulary.characters)
    assert first == second


def test_neural_generation_validates_start_temperature_length_and_vocabulary() -> None:
    vocabulary = CharacterVocabulary.from_text("ab")
    model = NeuralBigramModel(vocabulary.size)
    with pytest.raises(ValueError, match="not in the vocabulary"):
        generate_neural_text(model, vocabulary, "?", 2)
    for temperature in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="Temperature"):
            generate_neural_text(model, vocabulary, "a", 2, temperature=temperature)
    with pytest.raises(ValueError, match="length"):
        generate_neural_text(model, vocabulary, "a", -1)
    with pytest.raises(ValueError, match="does not match"):
        generate_neural_text(NeuralBigramModel(3), vocabulary, "a", 2)


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS hardware/runtime unavailable"
)
def test_neural_generation_runs_on_mps_when_available() -> None:
    vocabulary = CharacterVocabulary.from_text("abc")
    model = NeuralBigramModel(vocabulary.size).to("mps")
    text = generate_neural_text(model, vocabulary, "a", 8, seed=9)
    assert len(text) == 8
