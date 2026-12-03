"""Tests for the statistical character bigram baseline."""

import math

import pytest

from novellm.models.bigram import StatisticalBigramModel


def test_transition_counts_for_hello() -> None:
    model = StatisticalBigramModel().fit("hello")
    vocabulary = model.vocabulary
    assert vocabulary is not None
    ids = {character: index for index, character in enumerate(vocabulary.characters)}
    counts = model.transition_counts
    assert counts[ids["h"]][ids["e"]] == 1
    assert counts[ids["e"]][ids["l"]] == 1
    assert counts[ids["l"]][ids["l"]] == 1
    assert counts[ids["l"]][ids["o"]] == 1
    assert model.total_transitions == 4


def test_repeated_transitions_are_counted() -> None:
    model = StatisticalBigramModel().fit("ababa")
    vocabulary = model.vocabulary
    assert vocabulary is not None
    ids = {character: index for index, character in enumerate(vocabulary.characters)}
    assert model.transition_counts[ids["a"]][ids["b"]] == 2
    assert model.transition_counts[ids["b"]][ids["a"]] == 2


def test_single_character_corpus_has_no_transitions() -> None:
    model = StatisticalBigramModel().fit("x")
    assert model.total_transitions == 0
    assert model.transition_counts == ((0,),)
    assert model.transition_probabilities == ((0.0,),)
    assert model.next_character("x", seed=1) is None
    assert model.generate("x", length=8, seed=1) == "x"


@pytest.mark.parametrize("corpus", ["", [], ["", ""]])
def test_empty_corpus_is_rejected(corpus: object) -> None:
    with pytest.raises(ValueError, match="empty corpus"):
        StatisticalBigramModel().fit(corpus)  # type: ignore[arg-type]


def test_paragraph_newlines_are_counted_as_real_characters() -> None:
    model = StatisticalBigramModel().fit("ab\n\ncd")
    vocabulary = model.vocabulary
    assert vocabulary is not None
    ids = {character: index for index, character in enumerate(vocabulary.characters)}
    assert model.transition_counts[ids["b"]][ids["\n"]] == 1
    assert model.transition_counts[ids["\n"]][ids["\n"]] == 1
    assert model.transition_counts[ids["\n"]][ids["c"]] == 1


def test_separate_documents_do_not_get_boundary_transitions() -> None:
    model = StatisticalBigramModel().fit(["ab", "cd"])
    vocabulary = model.vocabulary
    assert vocabulary is not None
    ids = {character: index for index, character in enumerate(vocabulary.characters)}
    assert model.total_transitions == 2
    assert model.transition_counts[ids["b"]][ids["c"]] == 0


def test_supplied_vocabulary_is_preserved_and_receives_no_counts() -> None:
    from novellm.data.vocabulary import CharacterVocabulary

    vocabulary = CharacterVocabulary.from_text("abcd")
    model = StatisticalBigramModel(smoothing=1.0).fit(["ab"], vocabulary=vocabulary)
    assert model.vocabulary is vocabulary
    assert model.transition_counts == (
        (0, 1, 0, 0),
        (0, 0, 0, 0),
        (0, 0, 0, 0),
        (0, 0, 0, 0),
    )
    assert model.probabilities_for("c") == pytest.approx((0.25, 0.25, 0.25, 0.25))


def test_supplied_vocabulary_must_cover_training_text() -> None:
    from novellm.data.vocabulary import CharacterVocabulary

    with pytest.raises(ValueError, match="outside the vocabulary"):
        StatisticalBigramModel().fit(["ab"], vocabulary=CharacterVocabulary.from_text("a"))
    with pytest.raises(TypeError, match="CharacterVocabulary"):
        StatisticalBigramModel().fit(["ab"], vocabulary=object())  # type: ignore[arg-type]


def test_probabilities_match_conditional_transition_frequencies() -> None:
    model = StatisticalBigramModel().fit("abac")
    vocabulary = model.vocabulary
    assert vocabulary is not None
    ids = {character: index for index, character in enumerate(vocabulary.characters)}
    row = model.probabilities_for("a")
    assert row[ids["b"]] == pytest.approx(0.5)
    assert row[ids["c"]] == pytest.approx(0.5)
    assert all(
        probability == 0.0
        for character, probability in zip(vocabulary.characters, row)
        if character not in "bc"
    )


def test_observed_probability_rows_sum_to_one_and_all_values_are_finite() -> None:
    model = StatisticalBigramModel().fit("abacaba")
    for counts, probabilities in zip(model.transition_counts, model.transition_probabilities):
        if sum(counts):
            assert sum(probabilities) == pytest.approx(1.0)
        assert all(0.0 <= probability <= 1.0 for probability in probabilities)
        assert all(math.isfinite(probability) for probability in probabilities)


def test_unobserved_rows_are_zero_without_smoothing() -> None:
    model = StatisticalBigramModel().fit("ab")
    assert model.probabilities_for("b") == (0.0, 0.0)


def test_additive_smoothing_assigns_mass_to_unseen_transitions() -> None:
    model = StatisticalBigramModel(smoothing=1.0).fit("ab")
    vocabulary = model.vocabulary
    assert vocabulary is not None
    ids = {character: index for index, character in enumerate(vocabulary.characters)}
    assert model.probabilities_for("a")[ids["a"]] == pytest.approx(1.0 / 3.0)
    assert model.probabilities_for("a")[ids["b"]] == pytest.approx(2.0 / 3.0)
    assert model.probabilities_for("b") == pytest.approx((0.5, 0.5))


@pytest.mark.parametrize("smoothing", [-1.0, float("nan"), float("inf")])
def test_invalid_smoothing_is_rejected(smoothing: float) -> None:
    with pytest.raises(ValueError, match="Smoothing"):
        StatisticalBigramModel(smoothing=smoothing)


def test_generation_has_valid_characters_and_requested_length() -> None:
    model = StatisticalBigramModel(smoothing=0.1).fit("abacaba")
    vocabulary = model.vocabulary
    assert vocabulary is not None
    generated = model.generate("a", length=100, seed=7)
    assert len(generated) == 100
    assert set(generated).issubset(vocabulary.characters)


def test_generation_is_reproducible_for_the_same_seed() -> None:
    model = StatisticalBigramModel().fit("abac")
    assert model.generate("a", length=40, seed=23) == model.generate("a", length=40, seed=23)


def test_different_seeds_can_select_different_observed_successors() -> None:
    model = StatisticalBigramModel().fit("abac")
    outputs = {model.generate("a", length=2, seed=seed) for seed in range(20)}
    assert outputs == {"ab", "ac"}


def test_start_character_must_be_in_fitted_vocabulary() -> None:
    model = StatisticalBigramModel().fit("hello")
    with pytest.raises(ValueError, match="not in the fitted vocabulary"):
        model.generate("?", length=3, seed=1)
    with pytest.raises(ValueError, match="exactly one character"):
        model.next_character("he", seed=1)


def test_zero_length_generation_validates_start_then_returns_empty_text() -> None:
    model = StatisticalBigramModel().fit("hello")
    assert model.generate("h", length=0, seed=2) == ""
    with pytest.raises(ValueError, match="not in the fitted vocabulary"):
        model.generate("?", length=0, seed=2)


@pytest.mark.parametrize("temperature", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_temperature_is_rejected(temperature: float) -> None:
    model = StatisticalBigramModel().fit("ab")
    with pytest.raises(ValueError, match="Temperature"):
        model.generate("a", length=2, seed=1, temperature=temperature)


def test_generation_stops_at_a_character_without_observed_outgoing_edges() -> None:
    model = StatisticalBigramModel().fit("abc")
    assert model.generate("a", length=10, seed=1) == "abc"


def test_positive_smoothing_allows_generation_from_terminal_character() -> None:
    model = StatisticalBigramModel(smoothing=1.0).fit("ab")
    generated = model.generate("b", length=10, seed=1)
    assert len(generated) == 10


def test_unfitted_model_rejects_inspection_and_generation() -> None:
    model = StatisticalBigramModel()
    with pytest.raises(RuntimeError, match="Fit the bigram model"):
        _ = model.transition_counts
    with pytest.raises(RuntimeError, match="Fit the bigram model"):
        model.generate("a", length=1)
