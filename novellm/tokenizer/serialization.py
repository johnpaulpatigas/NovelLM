"""Versioned JSON serialization for NovelLM tokenizers."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple, Union

from novellm.tokenizer.base import ByteTokenizer, TokenizerError
from novellm.tokenizer.bpe import BPEMerge, BPETokenizer
from novellm.tokenizer.special_tokens import SpecialToken, SpecialTokenSet
from novellm.tokenizer.vocabulary import BASE_BYTE_COUNT, ByteVocabulary

FORMAT_NAME = "novellm-tokenizer"
FORMAT_VERSION = 1
BPE_FORMAT_VERSION = 2
SUPPORTED_TOKENIZER_TYPE = "byte"
BPE_TOKENIZER_TYPE = "bpe"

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
_BPE_TOP_LEVEL_KEYS = (
    "format",
    "format_version",
    "tokenizer_type",
    "metadata",
    "base_vocabulary",
    "special_tokens",
    "merges",
    "target_vocab_size",
    "vocab_size",
    "training_config",
    "corpus_provenance",
    "training_stats",
    "integrity",
)
_MERGE_KEYS = ("rank", "left_id", "right_id", "result_id", "bytes_hex", "frequency")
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


def tokenizer_to_dict(
    tokenizer: Union[ByteTokenizer, BPETokenizer],
) -> Dict[str, Any]:
    """Return a deterministic, JSON-compatible tokenizer specification."""
    if isinstance(tokenizer, ByteTokenizer):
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

    if isinstance(tokenizer, BPETokenizer):
        payload = {
            "format": FORMAT_NAME,
            "format_version": BPE_FORMAT_VERSION,
            "tokenizer_type": BPE_TOKENIZER_TYPE,
            "metadata": dict(TOKENIZER_METADATA),
            "base_vocabulary": {
                "kind": "utf8-byte",
                "size": BASE_BYTE_COUNT,
                "byte_values": list(range(BASE_BYTE_COUNT)),
            },
            "special_tokens": tokenizer.special_tokens.to_dicts(),
            "merges": [
                {
                    "rank": merge.rank,
                    "left_id": merge.left_id,
                    "right_id": merge.right_id,
                    "result_id": merge.result_id,
                    "bytes_hex": merge.merged_bytes.hex(),
                    "frequency": merge.frequency,
                }
                for merge in tokenizer.merges
            ],
            "target_vocab_size": tokenizer.target_vocab_size,
            "vocab_size": tokenizer.vocab_size,
            "training_config": tokenizer.training_config,
            "corpus_provenance": tokenizer.corpus_provenance,
            "training_stats": tokenizer.training_stats,
        }
        payload["integrity"] = _integrity_entry(payload)
        return payload

    raise TypeError(
        "tokenizer_to_dict requires a ByteTokenizer or BPETokenizer instance."
    )


def tokenizer_from_dict(
    payload: Mapping[str, Any],
) -> Union[ByteTokenizer, BPETokenizer]:
    """Validate a tokenizer specification and construct a tokenizer."""
    if not isinstance(payload, Mapping):
        raise TokenizerFormatError("Tokenizer data must be a JSON object.")

    version = payload.get("format_version")
    tokenizer_type = payload.get("tokenizer_type")
    if version == BPE_FORMAT_VERSION or tokenizer_type == BPE_TOKENIZER_TYPE:
        _require_exact_keys(payload, _BPE_TOP_LEVEL_KEYS, "tokenizer")
        _validate_bpe_header(payload)
        _validate_integrity(payload)
        _validate_metadata(payload["metadata"])
        _validate_base_vocabulary(payload["base_vocabulary"])
        specials = _validate_special_tokens(payload["special_tokens"])
        merges = _validate_bpe_merges(payload["merges"], specials)
        expected_vocab_size = BASE_BYTE_COUNT + specials.size + len(merges)
        vocab_size = payload["vocab_size"]
        if not isinstance(vocab_size, int) or isinstance(vocab_size, bool):
            raise TokenizerFormatError("vocab_size must be an integer.")
        if vocab_size != expected_vocab_size:
            raise TokenizerFormatError(
                "vocab_size {} does not match expected vocabulary size {}.".format(
                    vocab_size, expected_vocab_size
                )
            )
        target_vocab_size = payload["target_vocab_size"]
        if target_vocab_size is not None and (
            not isinstance(target_vocab_size, int) or isinstance(target_vocab_size, bool)
        ):
            raise TokenizerFormatError("target_vocab_size must be an integer or null.")
        return BPETokenizer(
            merges=merges,
            vocabulary=ByteVocabulary(),
            special_tokens=specials,
            target_vocab_size=target_vocab_size,
            training_config=payload["training_config"],
            corpus_provenance=payload["corpus_provenance"],
            training_stats=payload["training_stats"],
        )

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


def _validate_bpe_header(payload: Mapping[str, Any]) -> None:
    if payload["format"] != FORMAT_NAME:
        raise TokenizerFormatError(
            "Unsupported tokenizer format {!r}; expected {!r}.".format(
                payload["format"], FORMAT_NAME
            )
        )
    version = payload["format_version"]
    if not isinstance(version, int) or isinstance(version, bool):
        raise TokenizerFormatError("format_version must be an integer.")
    if version != BPE_FORMAT_VERSION:
        raise TokenizerFormatError(
            "Unsupported BPE tokenizer format version {}; expected {}.".format(
                version, BPE_FORMAT_VERSION
            )
        )
    if payload["tokenizer_type"] != BPE_TOKENIZER_TYPE:
        raise TokenizerFormatError(
            "Unsupported tokenizer type {!r}; expected {!r}.".format(
                payload["tokenizer_type"], BPE_TOKENIZER_TYPE
            )
        )


def _validate_bpe_merges(
    raw_merges: Any, specials: SpecialTokenSet
) -> Tuple[BPEMerge, ...]:
    if not isinstance(raw_merges, list):
        raise TokenizerFormatError("merges must be a JSON array.")
    first_merge_id = BASE_BYTE_COUNT + specials.size
    id_to_bytes: Dict[int, bytes] = {
        value: bytes([value]) for value in range(BASE_BYTE_COUNT)
    }
    seen_pairs: set = set()
    merges: List[BPEMerge] = []
    for expected_rank, entry in enumerate(raw_merges):
        if not isinstance(entry, Mapping):
            raise TokenizerFormatError("Each merge entry must be a JSON object.")
        _require_exact_keys(entry, _MERGE_KEYS, "merge")
        rank = entry["rank"]
        left_id = entry["left_id"]
        right_id = entry["right_id"]
        result_id = entry["result_id"]
        bytes_hex = entry["bytes_hex"]
        frequency = entry["frequency"]
        for name, val in (
            ("rank", rank),
            ("left_id", left_id),
            ("right_id", right_id),
            ("result_id", result_id),
            ("frequency", frequency),
        ):
            if not isinstance(val, int) or isinstance(val, bool):
                raise TokenizerFormatError("merge.{} must be an integer.".format(name))
        if rank != expected_rank:
            raise TokenizerFormatError(
                "Merge ranks must be contiguous from 0; expected {}, got {}.".format(
                    expected_rank, rank
                )
            )
        expected_result_id = first_merge_id + expected_rank
        if result_id != expected_result_id:
            raise TokenizerFormatError(
                "merge.result_id must be {}; got {}.".format(
                    expected_result_id, result_id
                )
            )
        if left_id not in id_to_bytes or right_id not in id_to_bytes:
            raise TokenizerFormatError(
                "Merge {} references unavailable token IDs ({}, {}).".format(
                    rank, left_id, right_id
                )
            )
        pair = (left_id, right_id)
        if pair in seen_pairs:
            raise TokenizerFormatError("Duplicate BPE merge pair {}.".format(pair))
        seen_pairs.add(pair)
        if not isinstance(bytes_hex, str):
            raise TokenizerFormatError("merge.bytes_hex must be a string.")
        try:
            merged_bytes = bytes.fromhex(bytes_hex)
        except ValueError as exc:
            raise TokenizerFormatError(
                "merge.bytes_hex is not valid hex: {!r}.".format(bytes_hex)
            ) from exc
        expected_bytes = id_to_bytes[left_id] + id_to_bytes[right_id]
        if merged_bytes != expected_bytes:
            raise TokenizerFormatError(
                "Merge {} bytes mismatch: expected {}, got {}.".format(
                    rank, expected_bytes.hex(), bytes_hex
                )
            )
        id_to_bytes[result_id] = merged_bytes
        merges.append(
            BPEMerge(
                rank=rank,
                left_id=left_id,
                right_id=right_id,
                result_id=result_id,
                merged_bytes=merged_bytes,
                frequency=frequency,
            )
        )
    return tuple(merges)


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
