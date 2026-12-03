"""Tests for versioned tokenizer JSON serialization and validation."""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import pytest

from novellm.tokenizer.base import ByteTokenizer
from novellm.tokenizer.serialization import (
    FORMAT_NAME,
    FORMAT_VERSION,
    TokenizerFormatError,
    load_tokenizer,
    save_tokenizer,
    tokenizer_from_dict,
    tokenizer_to_dict,
)


def _canonical(payload: Dict[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _resign(payload: Dict[str, Any]) -> Dict[str, Any]:
    unsigned = {key: value for key, value in payload.items() if key != "integrity"}
    payload["integrity"] = {
        "algorithm": "sha256",
        "digest": hashlib.sha256(_canonical(unsigned)).hexdigest(),
    }
    return payload


def _write_payload(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def test_save_and_load_round_trip_preserves_ids(tmp_path: Path) -> None:
    tokenizer = ByteTokenizer()
    path = save_tokenizer(tokenizer, tmp_path / "tokenizer.json")
    loaded = load_tokenizer(path)
    assert loaded.vocab_size == tokenizer.vocab_size
    assert dict(loaded.token_to_id) == dict(tokenizer.token_to_id)
    assert dict(loaded.id_to_token) == dict(tokenizer.id_to_token)
    assert loaded.decode(loaded.encode("Elowen\u2019s lantern\u2014still lit\u2026")) == (
        "Elowen\u2019s lantern\u2014still lit\u2026"
    )


def test_serialized_format_is_versioned_and_has_no_merges(tmp_path: Path) -> None:
    path = save_tokenizer(ByteTokenizer(), tmp_path / "tokenizer.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["format"] == FORMAT_NAME
    assert payload["format_version"] == FORMAT_VERSION == 1
    assert payload["tokenizer_type"] == "byte"
    assert payload["base_vocabulary"]["size"] == 256
    assert payload["base_vocabulary"]["byte_values"] == list(range(256))
    assert payload["merges"] == []
    assert payload["vocab_size"] == 260
    assert [entry["id"] for entry in payload["special_tokens"]] == [256, 257, 258, 259]
    assert payload["integrity"]["algorithm"] == "sha256"
    assert len(payload["integrity"]["digest"]) == 64


def test_save_is_deterministic(tmp_path: Path) -> None:
    first = save_tokenizer(ByteTokenizer(), tmp_path / "first.json")
    second = save_tokenizer(ByteTokenizer(), tmp_path / "second.json")
    assert first.read_bytes() == second.read_bytes()


def test_malformed_json_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text('{"format": "novellm-tokenizer",', encoding="utf-8")
    with pytest.raises(TokenizerFormatError, match="not valid JSON"):
        load_tokenizer(path)


def test_non_utf8_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(TokenizerFormatError, match="not valid UTF-8"):
        load_tokenizer(path)


def test_unsupported_version_is_rejected(tmp_path: Path) -> None:
    payload = tokenizer_to_dict(ByteTokenizer())
    payload["format_version"] = 999
    path = tmp_path / "future.json"
    _write_payload(path, payload)
    with pytest.raises(TokenizerFormatError, match="Unsupported tokenizer format version"):
        load_tokenizer(path)


def test_unsupported_tokenizer_type_is_rejected() -> None:
    payload = tokenizer_to_dict(ByteTokenizer())
    payload["tokenizer_type"] = "wordpiece"
    payload = _resign(payload)
    with pytest.raises(TokenizerFormatError, match="Unsupported tokenizer type"):
        tokenizer_from_dict(payload)


def test_incompatible_metadata_is_rejected() -> None:
    payload = tokenizer_to_dict(ByteTokenizer())
    payload["metadata"]["language_scope"] = "multilingual"
    payload = _resign(payload)
    with pytest.raises(TokenizerFormatError, match="Incompatible tokenizer metadata"):
        tokenizer_from_dict(payload)


def test_integrity_tampering_is_rejected() -> None:
    payload = tokenizer_to_dict(ByteTokenizer())
    payload["vocab_size"] = 999
    with pytest.raises(TokenizerFormatError, match="integrity check failed"):
        tokenizer_from_dict(payload)


def test_duplicate_special_token_ids_are_rejected() -> None:
    payload = tokenizer_to_dict(ByteTokenizer())
    payload["special_tokens"][1]["id"] = payload["special_tokens"][0]["id"]
    payload = _resign(payload)
    with pytest.raises(TokenizerFormatError, match="Duplicate special-token ID"):
        tokenizer_from_dict(payload)


def test_duplicate_special_token_strings_are_rejected() -> None:
    payload = tokenizer_to_dict(ByteTokenizer())
    payload["special_tokens"][1]["token"] = payload["special_tokens"][0]["token"]
    payload = _resign(payload)
    with pytest.raises(TokenizerFormatError, match="Duplicate special-token string"):
        tokenizer_from_dict(payload)


def test_duplicate_base_byte_values_are_rejected() -> None:
    payload = tokenizer_to_dict(ByteTokenizer())
    payload["base_vocabulary"]["byte_values"][1] = 0
    payload = _resign(payload)
    with pytest.raises(TokenizerFormatError, match="ordered byte values"):
        tokenizer_from_dict(payload)


def test_non_integer_base_byte_values_are_rejected() -> None:
    payload = tokenizer_to_dict(ByteTokenizer())
    payload["base_vocabulary"]["byte_values"][1] = True
    payload = _resign(payload)
    with pytest.raises(TokenizerFormatError, match="only integers"):
        tokenizer_from_dict(payload)


def test_duplicate_json_keys_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "duplicate-keys.json"
    path.write_text(
        '{"format": "novellm-tokenizer", "format": "novellm-tokenizer"}',
        encoding="utf-8",
    )
    with pytest.raises(TokenizerFormatError, match="duplicate key"):
        load_tokenizer(path)


def test_non_finite_json_numbers_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "nan.json"
    path.write_text('{"format": NaN}', encoding="utf-8")
    with pytest.raises(TokenizerFormatError, match="numeric constant"):
        load_tokenizer(path)


def test_missing_and_extra_keys_are_rejected() -> None:
    missing = tokenizer_to_dict(ByteTokenizer())
    del missing["integrity"]
    with pytest.raises(TokenizerFormatError, match="missing required keys"):
        tokenizer_from_dict(missing)

    extra = tokenizer_to_dict(ByteTokenizer())
    extra["surprise"] = True
    extra = _resign(extra)
    with pytest.raises(TokenizerFormatError, match="unsupported keys"):
        tokenizer_from_dict(extra)


def test_non_empty_merges_are_rejected() -> None:
    payload = tokenizer_to_dict(ByteTokenizer())
    payload["merges"] = [["e", "l"]]
    payload = _resign(payload)
    with pytest.raises(TokenizerFormatError, match="merges must be empty"):
        tokenizer_from_dict(payload)


def test_vocab_size_mismatch_is_rejected() -> None:
    payload = tokenizer_to_dict(ByteTokenizer())
    payload["vocab_size"] = 259
    payload = _resign(payload)
    with pytest.raises(TokenizerFormatError, match="does not match"):
        tokenizer_from_dict(payload)


def test_missing_special_definition_is_a_valid_but_smaller_vocabulary() -> None:
    payload = tokenizer_to_dict(ByteTokenizer())
    payload["special_tokens"] = payload["special_tokens"][:2]
    payload["vocab_size"] = 258
    payload = _resign(payload)
    tokenizer = tokenizer_from_dict(payload)
    assert tokenizer.vocab_size == 258
    assert tokenizer.decode_special(257) == "<|bos|>"
