"""Versioned JSON serialization for NovelLM tokenizers."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple, Union

from novellm.tokenizer.base import ByteTokenizer, TokenizerError
from novellm.tokenizer.special_tokens import SpecialToken, SpecialTokenSet
from novellm.tokenizer.vocabulary import BASE_BYTE_COUNT, ByteVocabulary

FORMAT_NAME = "novellm-tokenizer"
FORMAT_VERSION = 1
SUPPORTED_TOKENIZER_TYPE = "byte"

TOKENIZER_METADATA: Mapping[str, str] = {
    "language_scope": "English",
    "normalization": "none",
    "base_encoding": "UTF-8",
    "token_order": (
        "byte values 0-255, then special tokens by ID, "
        "then learned merges in merge order"
    ),
}

_INTEGRITY_ALGORITHM = "sha256"
_TOP_LEVEL_KEYS = (
    "format",
    "format_version",
    "tokenizer_type",
    "metadata",
    "base_vocabulary",
    "special_tokens",
    "merges",
    "vocab_size",
    "integrity",
)
_BASE_VOCABULARY_KEYS = ("kind", "size", "byte_values")
_SPECIAL_TOKEN_KEYS = ("token", "id", "purpose")
_INTEGRITY_KEYS = ("algorithm", "digest")


class TokenizerFormatError(TokenizerError):
    """Raised when a tokenizer file is malformed, corrupt, or incompatible."""


def _canonical_json(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _integrity_entry(payload: Mapping[str, Any]) -> Dict[str, str]:
    digest = hashlib.sha256(_canonical_json(payload)).hexdigest()
    return {"algorithm": _INTEGRITY_ALGORITHM, "digest": digest}


def tokenizer_to_dict(tokenizer: ByteTokenizer) -> Dict[str, Any]:
    """Return a deterministic, JSON-compatible tokenizer specification."""
    if not isinstance(tokenizer, ByteTokenizer):
        raise TypeError("tokenizer_to_dict requires a ByteTokenizer instance.")
    payload: Dict[str, Any] = {
        "format": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        "tokenizer_type": SUPPORTED_TOKENIZER_TYPE,
        "metadata": dict(TOKENIZER_METADATA),
        "base_vocabulary": {
            "kind": "utf8-byte",
            "size": BASE_BYTE_COUNT,
            "byte_values": list(range(BASE_BYTE_COUNT)),
        },
        "special_tokens": tokenizer.special_tokens.to_dicts(),
        "merges": [],
        "vocab_size": tokenizer.vocab_size,
    }
    payload["integrity"] = _integrity_entry(payload)
    return payload


def tokenizer_from_dict(payload: Mapping[str, Any]) -> ByteTokenizer:
    """Validate a tokenizer specification and construct a byte tokenizer."""
    if not isinstance(payload, Mapping):
        raise TokenizerFormatError("Tokenizer data must be a JSON object.")

    _require_exact_keys(payload, _TOP_LEVEL_KEYS, "tokenizer")
    _validate_header(payload)
    _validate_integrity(payload)
    _validate_metadata(payload["metadata"])
    _validate_base_vocabulary(payload["base_vocabulary"])
    specials = _validate_special_tokens(payload["special_tokens"])
    _validate_merges(payload["merges"])
    expected_vocab_size = BASE_BYTE_COUNT + specials.size
    vocab_size = payload["vocab_size"]
    if not isinstance(vocab_size, int) or isinstance(vocab_size, bool):
        raise TokenizerFormatError("vocab_size must be an integer.")
    if vocab_size != expected_vocab_size:
        raise TokenizerFormatError(
            "vocab_size {} does not match the {} byte tokens plus {} special tokens.".format(
                vocab_size, BASE_BYTE_COUNT, specials.size
            )
        )

    tokenizer = ByteTokenizer(
        vocabulary=ByteVocabulary(),
        special_tokens=specials,
    )
    if tokenizer.vocab_size != vocab_size:
        raise TokenizerFormatError(
            "Constructed vocabulary size {} does not match serialized size {}.".format(
                tokenizer.vocab_size, vocab_size
            )
        )
    return tokenizer


def save_tokenizer(tokenizer: ByteTokenizer, path: Union[str, Path]) -> Path:
    """Write a tokenizer specification atomically as strict JSON."""
    destination = Path(path)
    payload = tokenizer_to_dict(tokenizer)
    text = json.dumps(
        payload,
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=".{}-".format(destination.name),
        suffix=".tmp",
        dir=str(destination.parent),
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as output:
            output.write(text)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_name, destination)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise
    return destination


def load_tokenizer(path: Union[str, Path]) -> ByteTokenizer:
    """Read and validate a tokenizer specification from a JSON file."""
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise TokenizerFormatError(
            "Tokenizer file is not valid UTF-8: {}.".format(exc.reason)
        ) from exc
    try:
        payload = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_finite_number,
        )
    except json.JSONDecodeError as exc:
        raise TokenizerFormatError(
            "Tokenizer file is not valid JSON: {}.".format(exc.msg)
        ) from exc
    return tokenizer_from_dict(payload)


def _reject_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise TokenizerFormatError(
                "Tokenizer JSON contains duplicate key {!r}.".format(key)
            )
        result[key] = value
    return result


def _reject_non_finite_number(value: str) -> Any:
    raise TokenizerFormatError(
        "Tokenizer JSON contains the unsupported numeric constant {}.".format(value)
    )


def _require_exact_keys(
    payload: Mapping[str, Any], expected: Tuple[str, ...], label: str
) -> None:
    actual = set(payload.keys())
    expected_set = set(expected)
    missing = sorted(expected_set.difference(actual))
    extra = sorted(actual.difference(expected_set))
    if missing:
        raise TokenizerFormatError(
            "{} is missing required keys: {}.".format(label, ", ".join(missing))
        )
    if extra:
        raise TokenizerFormatError(
            "{} contains unsupported keys: {}.".format(label, ", ".join(extra))
        )


def _validate_header(payload: Mapping[str, Any]) -> None:
    if payload["format"] != FORMAT_NAME:
        raise TokenizerFormatError(
            "Unsupported tokenizer format {!r}; expected {!r}.".format(
                payload["format"], FORMAT_NAME
            )
        )
    version = payload["format_version"]
    if not isinstance(version, int) or isinstance(version, bool):
        raise TokenizerFormatError("format_version must be an integer.")
    if version != FORMAT_VERSION:
        raise TokenizerFormatError(
            "Unsupported tokenizer format version {}; this build supports version {}.".format(
                version, FORMAT_VERSION
            )
        )
    if payload["tokenizer_type"] != SUPPORTED_TOKENIZER_TYPE:
        raise TokenizerFormatError(
            "Unsupported tokenizer type {!r}; M2.1 supports {!r}.".format(
                payload["tokenizer_type"], SUPPORTED_TOKENIZER_TYPE
            )
        )


def _validate_integrity(payload: Mapping[str, Any]) -> None:
    integrity = payload["integrity"]
    if not isinstance(integrity, Mapping):
        raise TokenizerFormatError("integrity must be a JSON object.")
    _require_exact_keys(integrity, _INTEGRITY_KEYS, "integrity")
    if integrity["algorithm"] != _INTEGRITY_ALGORITHM:
        raise TokenizerFormatError(
            "Unsupported integrity algorithm {!r}.".format(integrity["algorithm"])
        )
    digest = integrity["digest"]
    if not isinstance(digest, str) or len(digest) != 64:
        raise TokenizerFormatError("integrity.digest must be a 64-character string.")
    unsigned = {key: value for key, value in payload.items() if key != "integrity"}
    expected_digest = hashlib.sha256(_canonical_json(unsigned)).hexdigest()
    if digest != expected_digest:
        raise TokenizerFormatError(
            "Tokenizer integrity check failed; the file may be corrupted or edited."
        )


def _validate_metadata(metadata: Any) -> None:
    if not isinstance(metadata, Mapping):
        raise TokenizerFormatError("metadata must be a JSON object.")
    expected = dict(TOKENIZER_METADATA)
    if dict(metadata) != expected:
        raise TokenizerFormatError(
            "Incompatible tokenizer metadata; expected English, no normalization, "
            "UTF-8 byte foundations."
        )


def _validate_base_vocabulary(base: Any) -> None:
    if not isinstance(base, Mapping):
        raise TokenizerFormatError("base_vocabulary must be a JSON object.")
    _require_exact_keys(base, _BASE_VOCABULARY_KEYS, "base_vocabulary")
    if base["kind"] != "utf8-byte":
        raise TokenizerFormatError(
            "Unsupported base vocabulary kind {!r}.".format(base["kind"])
        )
    base_size = base["size"]
    if (
        not isinstance(base_size, int)
        or isinstance(base_size, bool)
        or base_size != BASE_BYTE_COUNT
    ):
        raise TokenizerFormatError(
            "Base vocabulary size must be {}.".format(BASE_BYTE_COUNT)
        )
    byte_values = base["byte_values"]
    if not isinstance(byte_values, list) or len(byte_values) != BASE_BYTE_COUNT:
        raise TokenizerFormatError(
            "base_vocabulary.byte_values must contain exactly {} entries.".format(
                BASE_BYTE_COUNT
            )
        )
    if any(
        not isinstance(value, int) or isinstance(value, bool) for value in byte_values
    ):
        raise TokenizerFormatError(
            "base_vocabulary.byte_values must contain only integers."
        )
    if byte_values != list(range(BASE_BYTE_COUNT)):
        raise TokenizerFormatError(
            "base_vocabulary.byte_values must be the ordered byte values 0-{}.".format(
                BASE_BYTE_COUNT - 1
            )
        )


def _validate_special_tokens(entries: Any) -> SpecialTokenSet:
    if not isinstance(entries, list):
        raise TokenizerFormatError("special_tokens must be a JSON array.")
    specials: List[SpecialToken] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise TokenizerFormatError(
                "special_tokens[{}] must be a JSON object.".format(index)
            )
        _require_exact_keys(
            entry, _SPECIAL_TOKEN_KEYS, "special_tokens[{}]".format(index)
        )
        token = entry["token"]
        token_id = entry["id"]
        purpose = entry["purpose"]
        if not isinstance(token, str) or not token:
            raise TokenizerFormatError(
                "special_tokens[{}].token must be a non-empty string.".format(index)
            )
        if not isinstance(token_id, int) or isinstance(token_id, bool):
            raise TokenizerFormatError(
                "special_tokens[{}].id must be an integer.".format(index)
            )
        if not isinstance(purpose, str):
            raise TokenizerFormatError(
                "special_tokens[{}].purpose must be a string.".format(index)
            )
        specials.append(SpecialToken(token=token, id=token_id, purpose=purpose))
    try:
        return SpecialTokenSet(specials)
    except (TypeError, ValueError) as exc:
        raise TokenizerFormatError(
            "Invalid special-token definitions: {}.".format(exc)
        ) from exc


def _validate_merges(merges: Any) -> None:
    if not isinstance(merges, list):
        raise TokenizerFormatError("merges must be a JSON array.")
    if merges:
        raise TokenizerFormatError(
            "M2.1 byte tokenizers do not support learned merges; merges must be empty."
        )
