"""Tests for M1.1 corpus loading and character vocabulary."""

from pathlib import Path

import pytest

from novellm.data.corpus import load_corpus, load_sample_corpus
from novellm.data.vocabulary import CharacterVocabulary


def test_sample_corpus_loads_with_paragraph_boundaries() -> None:
    text = load_sample_corpus()
    assert "\n\n" in text
    assert "Mira" in text


def test_corpus_loader_normalizes_line_endings_only(tmp_path: Path) -> None:
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_bytes("first\r\n\rsecond  \n".encode("utf-8"))
    assert load_corpus(corpus_path) == "first\n\nsecond  \n"


def test_vocabulary_is_sorted_and_deterministic() -> None:
    first = CharacterVocabulary.from_text("hello")
    second = CharacterVocabulary.from_text("olleh")
    assert first.characters == ("e", "h", "l", "o")
    assert first.characters == second.characters
    assert first.size == 4


def test_encoding_and_decoding_round_trip_hello() -> None:
    vocabulary = CharacterVocabulary.from_text("hello")
    encoded = vocabulary.encode("hello")
    assert encoded == [1, 0, 2, 2, 3]
    assert vocabulary.decode(encoded) == "hello"


def test_encoding_rejects_unknown_characters() -> None:
    vocabulary = CharacterVocabulary.from_text("hello")
    with pytest.raises(ValueError, match="outside the vocabulary"):
        vocabulary.encode("help!")


def test_empty_vocabulary_input_is_invalid() -> None:
    with pytest.raises(ValueError, match="empty text"):
        CharacterVocabulary.from_text("")


def test_vocabulary_rejects_duplicate_or_multichar_entries() -> None:
    with pytest.raises(ValueError, match="unique"):
        CharacterVocabulary(["a", "a"])
    with pytest.raises(ValueError, match="exactly one character"):
        CharacterVocabulary(["ab"])


def test_decoding_rejects_invalid_ids() -> None:
    vocabulary = CharacterVocabulary.from_text("hi")
    with pytest.raises(ValueError, match="outside the vocabulary range"):
        vocabulary.decode([-1])
    with pytest.raises(ValueError, match="outside the vocabulary range"):
        vocabulary.decode([vocabulary.size])
    with pytest.raises(TypeError, match="must be integers"):
        vocabulary.decode([1.2])
