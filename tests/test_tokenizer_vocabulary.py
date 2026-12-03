"""Tests for byte vocabulary and reserved special-token definitions."""

import pytest

from novellm.tokenizer.special_tokens import (
    DEFAULT_SPECIAL_TOKENS,
    SpecialToken,
    SpecialTokenSet,
)
from novellm.tokenizer.vocabulary import BASE_BYTE_COUNT, ByteVocabulary


def test_byte_vocabulary_contains_every_byte_value() -> None:
    vocabulary = ByteVocabulary()
    assert vocabulary.size == 256
    assert BASE_BYTE_COUNT == 256
    for value in range(256):
        assert vocabulary.token_to_id[bytes([value])] == value
        assert vocabulary.id_to_token[value] == bytes([value])
        assert vocabulary.id_for_byte(value) == value
        assert vocabulary.byte_for_id(value) == value


def test_byte_vocabulary_rejects_out_of_range_values() -> None:
    vocabulary = ByteVocabulary()
    with pytest.raises(ValueError, match="outside the range"):
        vocabulary.id_for_byte(-1)
    with pytest.raises(ValueError, match="outside the range"):
        vocabulary.id_for_byte(256)
    with pytest.raises(ValueError, match="not a base byte ID"):
        vocabulary.byte_for_id(256)
    with pytest.raises(TypeError, match="must be integers"):
        vocabulary.id_for_byte(1.5)


def test_default_special_token_ids_are_stable() -> None:
    tokens = SpecialTokenSet.default()
    assert [special.token for special in tokens.tokens] == [
        "<|pad|>",
        "<|bos|>",
        "<|eos|>",
        "<|sep|>",
    ]
    assert [special.id for special in tokens.tokens] == [256, 257, 258, 259]
    assert tokens.id_for_token("<|bos|>") == 257
    assert tokens.token_for_id(258) == "<|eos|>"


def test_special_token_set_rejects_duplicate_tokens_and_ids() -> None:
    with pytest.raises(ValueError, match="Duplicate special-token string"):
        SpecialTokenSet(
            [
                SpecialToken("<|one|>", 256, "first"),
                SpecialToken("<|one|>", 257, "duplicate"),
            ]
        )
    with pytest.raises(ValueError, match="Duplicate special-token ID"):
        SpecialTokenSet(
            [
                SpecialToken("<|one|>", 256, "first"),
                SpecialToken("<|two|>", 256, "duplicate"),
            ]
        )


def test_special_token_set_rejects_collisions_and_gaps() -> None:
    with pytest.raises(ValueError, match="collides with the byte vocabulary"):
        SpecialTokenSet([SpecialToken("<|bad|>", 255, "collision")])
    with pytest.raises(ValueError, match="contiguous"):
        SpecialTokenSet([SpecialToken("<|gap|>", 257, "gap")])


def test_special_token_set_rejects_invalid_entries() -> None:
    with pytest.raises(TypeError, match="SpecialToken"):
        SpecialTokenSet(["not-a-special-token"])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="non-empty"):
        SpecialTokenSet([SpecialToken("", 256, "empty")])
    with pytest.raises(TypeError, match="must be integers"):
        SpecialTokenSet([SpecialToken("<|bad|>", True, "bool")])  # type: ignore[arg-type]


def test_default_special_definitions_are_complete() -> None:
    assert len(DEFAULT_SPECIAL_TOKENS) == 4
    assert all(special.purpose for special in DEFAULT_SPECIAL_TOKENS)
