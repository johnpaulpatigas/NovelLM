"""Tests for UTF-8 byte encoding, decoding, and special-token boundaries."""

import pytest

from novellm.tokenizer.base import ByteTokenizer, TokenizerError
from tests.fixtures.literary_text import LITERARY_FIXTURES


def _round_trip(text: str) -> None:
    tokenizer = ByteTokenizer()
    encoded = tokenizer.encode(text)
    assert isinstance(encoded, list)
    assert all(isinstance(token_id, int) for token_id in encoded)
    assert tokenizer.decode(encoded) == text
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_ascii_encoding_matches_byte_values() -> None:
    tokenizer = ByteTokenizer()
    text = "She couldn't believe it."
    assert tokenizer.encode(text) == list(text.encode("utf-8"))
    assert tokenizer.encode("") == []
    assert tokenizer.decode([]) == ""


def test_all_ascii_byte_ids_decode_to_ascii() -> None:
    tokenizer = ByteTokenizer()
    assert tokenizer.decode(list(range(128))) == "".join(chr(value) for value in range(128))


def test_literary_typography_round_trips_exactly() -> None:
    typography = (
        "\u201cCurly double quotes\u201d and \u2018curly singles\u2019; "
        "an em dash\u2014here\u2014and an en dash \u2013 there; "
        "an ellipsis\u2026 and a non-breaking\u00a0space; "
        "caf\u00e9, na\u00efve, r\u00e9sum\u00e9, \u00e6ther, \u0153uvre."
    )
    _round_trip(typography)


def test_curly_quotes_apostrophes_and_dashes_encode_as_utf8() -> None:
    tokenizer = ByteTokenizer()
    text = "\u201cDon\u2019t\u2014please\u2026\u201d"
    assert tokenizer.encode(text) == list(text.encode("utf-8"))
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_whitespace_tabs_newlines_and_paragraphs_are_preserved() -> None:
    text = "Chapter One\n\n\tFirst line  \r\n\r\nSecond paragraph.\n"
    _round_trip(text)


def test_every_literary_fixture_round_trips() -> None:
    tokenizer = ByteTokenizer()
    for name, text in LITERARY_FIXTURES.items():
        encoded = tokenizer.encode(text)
        assert tokenizer.decode(encoded) == text, name
        if text:
            assert len(encoded) >= len(text.encode("utf-8"))


def test_long_synthetic_passage_round_trips() -> None:
    text = "\n\n".join(
        [
            "Chapter Twelve\n\nThe Sorrowglass",
            LITERARY_FIXTURES["long_paragraph"],
            LITERARY_FIXTURES["dialogue"],
            LITERARY_FIXTURES["scene_break"],
        ]
    )
    _round_trip(text)


def test_batch_encoding_and_decoding_preserve_order() -> None:
    tokenizer = ByteTokenizer()
    texts = [
        LITERARY_FIXTURES["dialogue"],
        "",
        LITERARY_FIXTURES["curly_apostrophes"],
    ]
    encoded = tokenizer.encode_batch(texts)
    assert len(encoded) == len(texts)
    assert tokenizer.decode_batch(encoded) == texts


def test_encode_rejects_non_strings_and_unencodable_surrogates() -> None:
    tokenizer = ByteTokenizer()
    with pytest.raises(TypeError, match="Text must be a string"):
        tokenizer.encode(b"bytes")  # type: ignore[arg-type]
    with pytest.raises(TokenizerError, match="cannot be encoded as UTF-8"):
        tokenizer.encode("bad \ud800 surrogate")


def test_decode_rejects_invalid_ids_and_types() -> None:
    tokenizer = ByteTokenizer()
    with pytest.raises(TokenizerError, match="outside the vocabulary range"):
        tokenizer.decode([-1])
    with pytest.raises(TokenizerError, match="outside the vocabulary range"):
        tokenizer.decode([tokenizer.vocab_size])
    with pytest.raises(TypeError, match="must be integers"):
        tokenizer.decode([1.5])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="must be integers"):
        tokenizer.decode([True])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="iterable of integers"):
        tokenizer.decode("101")  # type: ignore[arg-type]


def test_decode_rejects_malformed_utf8_without_replacement() -> None:
    tokenizer = ByteTokenizer()
    for malformed in ([0xFF], [0xC3], [0xE2, 0x80], [0x80]):
        with pytest.raises(TokenizerError, match="invalid UTF-8"):
            tokenizer.decode(malformed)


def test_ordinary_text_is_never_interpreted_as_special_tokens() -> None:
    tokenizer = ByteTokenizer()
    text = "Literal <|bos|>, <|eos|>, <|pad|>, and <|sep|> markers."
    encoded = tokenizer.encode(text)
    assert 256 not in encoded
    assert 257 not in encoded
    assert 258 not in encoded
    assert 259 not in encoded
    assert tokenizer.decode(encoded) == text


def test_special_tokens_require_explicit_encoding_and_decoding() -> None:
    tokenizer = ByteTokenizer()
    assert tokenizer.encode_special("<|bos|>") == [257]
    assert tokenizer.special_token_id("<|pad|>") == 256
    with pytest.raises(TokenizerError, match="include_special=True"):
        tokenizer.decode([256, 257])
    assert (
        tokenizer.decode([256, 257, 258, 259], include_special=True)
        == "<|pad|><|bos|><|eos|><|sep|>"
    )
    assert tokenizer.decode_special(259) == "<|sep|>"


def test_mixed_byte_and_special_decoding_keeps_order() -> None:
    tokenizer = ByteTokenizer()
    encoded = tokenizer.encode("A") + tokenizer.encode_special("<|sep|>") + tokenizer.encode("B")
    assert tokenizer.decode(encoded, include_special=True) == "A<|sep|>B"
    with pytest.raises(TokenizerError, match="include_special=True"):
        tokenizer.decode(encoded)


def test_token_maps_cover_bytes_and_specials() -> None:
    tokenizer = ByteTokenizer()
    assert tokenizer.vocab_size == 260
    assert tokenizer.base_vocabulary_size == 256
    assert tokenizer.token_to_id[b"A"] == 65
    assert tokenizer.token_to_id["<|bos|>"] == 257
    assert tokenizer.id_to_token[65] == b"A"
    assert tokenizer.id_to_token[257] == "<|bos|>"
    assert len(tokenizer.token_to_id) == 260
    assert len(tokenizer.id_to_token) == 260
    for token, token_id in tokenizer.token_to_id.items():
        assert tokenizer.id_to_token[token_id] == token


def test_unknown_special_token_errors_are_clear() -> None:
    tokenizer = ByteTokenizer()
    with pytest.raises(ValueError, match="Unknown special token"):
        tokenizer.special_token_id("<|missing|>")
    with pytest.raises(ValueError, match="not a reserved special-token ID"):
        tokenizer.decode_special(12)
    with pytest.raises(TokenizerError, match="special token"):
        tokenizer.decode([257])
