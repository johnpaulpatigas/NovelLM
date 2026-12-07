"""Token-dataset models and the reproducible on-disk artifact format.

The M3.1 dataset is deliberately simple: token IDs are stored as contiguous
little-endian ``uint32`` values, while one JSON-lines record per sequence keeps
book, chapter, and paragraph provenance.  A strict manifest ties the files
together with SHA-256 digests and records the tokenizer and split settings.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from array import array
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from novellm.corpus.io import (
    CorpusError,
    read_json,
    sha256_file,
    utc_now_iso,
    write_json_atomic,
)

DATASET_FORMAT_NAME = "novellm-token-dataset"
DATASET_FORMAT_VERSION = 1
DATASET_FORMAT_VERSION_CHAPTER = 2
SUPPORTED_DATASET_FORMAT_VERSIONS = (
    DATASET_FORMAT_VERSION,
    DATASET_FORMAT_VERSION_CHAPTER,
)
MANIFEST_FILENAME = "manifest.json"
TOKENS_FILENAME = "tokens.bin"
RECORDS_FILENAME = "records.jsonl"
SPLIT_NAMES = ("train", "validation")
SPLIT_STRATEGIES = ("chapter", "book")
WINDOW_STRATEGIES = ("disjoint",)
PACKING_SCOPES = ("paragraph", "chapter")
PAD_TOKEN_TEXT = "<|pad|>"
SEP_TOKEN_TEXT = "<|sep|>"
TOKEN_BYTES = 4


class DatasetError(ValueError):
    """Raised when dataset preparation or artifact handling cannot proceed."""


@dataclass(frozen=True)
class DatasetConfig:
    """Sequence and split settings shared by preparation and batching."""

    context_length: int = 128
    split_strategy: str = "chapter"
    validation_fraction: float = 0.1
    seed: int = 17
    window_strategy: str = "disjoint"
    packing_scope: str = "paragraph"

    def __post_init__(self) -> None:
        if (
            not isinstance(self.context_length, int)
            or isinstance(self.context_length, bool)
            or self.context_length < 1
        ):
            raise ValueError("context_length must be a positive integer.")
        if self.split_strategy not in SPLIT_STRATEGIES:
            raise ValueError(
                "split_strategy must be one of {}.".format(
                    ", ".join(SPLIT_STRATEGIES)
                )
            )
        if (
            not isinstance(self.validation_fraction, (int, float))
            or isinstance(self.validation_fraction, bool)
            or not 0.0 < float(self.validation_fraction) < 1.0
        ):
            raise ValueError(
                "validation_fraction must be a number strictly between 0 and 1."
            )
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ValueError("seed must be an integer.")
        if self.window_strategy not in WINDOW_STRATEGIES:
            raise ValueError(
                "window_strategy must be one of {}.".format(
                    ", ".join(WINDOW_STRATEGIES)
                )
            )
        if self.packing_scope not in PACKING_SCOPES:
            raise ValueError(
                "packing_scope must be one of {}.".format(", ".join(PACKING_SCOPES))
            )

    @property
    def window_tokens(self) -> int:
        """Return the number of stored tokens per full causal window."""
        return self.context_length + 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "context_length": self.context_length,
            "split_strategy": self.split_strategy,
            "validation_fraction": float(self.validation_fraction),
            "seed": self.seed,
            "window_strategy": self.window_strategy,
            "packing_scope": self.packing_scope,
        }


@dataclass(frozen=True)
class TokenizerReference:
    """Self-contained identity for the tokenizer used to create a dataset."""

    path: str
    identifier: str
    sha256: str
    integrity_digest: str
    format: str
    format_version: int
    algorithm_version: str
    vocab_size: int
    base_vocabulary_size: int
    special_tokens: Tuple[Tuple[str, int], ...]
    learned_merges: int

    @property
    def version(self) -> str:
        """Return the serialized tokenizer format version as a string."""
        return str(self.format_version)

    def special_token_id(self, token: str) -> int:
        for name, token_id in self.special_tokens:
            if name == token:
                return token_id
        raise DatasetError(
            "Tokenizer {!r} does not define the required special token {!r}.".format(
                self.identifier, token
            )
        )

    @property
    def pad_token_id(self) -> int:
        return self.special_token_id(PAD_TOKEN_TEXT)

    @property
    def special_token_ids(self) -> frozenset:
        return frozenset(token_id for _, token_id in self.special_tokens)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "identifier": self.identifier,
            "sha256": self.sha256,
            "integrity_digest": self.integrity_digest,
            "format": self.format,
            "format_version": self.format_version,
            "algorithm_version": self.algorithm_version,
            "vocab_size": self.vocab_size,
            "base_vocabulary_size": self.base_vocabulary_size,
            "special_tokens": [
                {"token": token, "id": token_id}
                for token, token_id in self.special_tokens
            ],
            "learned_merges": self.learned_merges,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TokenizerReference":
        if not isinstance(payload, Mapping):
            raise DatasetError("Dataset tokenizer metadata must be an object.")
        try:
            raw_specials = payload["special_tokens"]
            if not isinstance(raw_specials, list):
                raise DatasetError("tokenizer.special_tokens must be an array.")
            specials: List[Tuple[str, int]] = []
            for entry in raw_specials:
                if not isinstance(entry, Mapping):
                    raise DatasetError(
                        "Each tokenizer.special_tokens entry must be an object."
                    )
                token = entry.get("token")
                token_id = entry.get("id")
                if not isinstance(token, str) or not token:
                    raise DatasetError(
                        "tokenizer.special_tokens[].token must be a non-empty string."
                    )
                if not isinstance(token_id, int) or isinstance(token_id, bool):
                    raise DatasetError(
                        "tokenizer.special_tokens[].id must be an integer."
                    )
                specials.append((token, token_id))
            reference = cls(
                path=str(payload["path"]),
                identifier=str(payload["identifier"]),
                sha256=str(payload["sha256"]),
                integrity_digest=str(payload["integrity_digest"]),
                format=str(payload["format"]),
                format_version=_require_int(
                    payload["format_version"], "tokenizer.format_version"
                ),
                algorithm_version=str(payload["algorithm_version"]),
                vocab_size=_require_int(
                    payload["vocab_size"], "tokenizer.vocab_size"
                ),
                base_vocabulary_size=_require_int(
                    payload["base_vocabulary_size"],
                    "tokenizer.base_vocabulary_size",
                ),
                special_tokens=tuple(specials),
                learned_merges=_require_int(
                    payload["learned_merges"], "tokenizer.learned_merges"
                ),
            )
        except KeyError as exc:
            raise DatasetError(
                "Dataset tokenizer metadata is missing {!r}.".format(exc.args[0])
            ) from exc
        if reference.pad_token_id is None:
            raise DatasetError("Dataset tokenizer does not define a padding token.")
        return reference


@dataclass(frozen=True)
class CorpusParagraph:
    """One preserved source paragraph, optionally already tokenized."""

    paragraph_index: int
    paragraph_id: str
    kind: str
    text: str
    raw_text_length: Optional[int]
    token_ids: Optional[Tuple[int, ...]] = None

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()

    @property
    def text_length(self) -> int:
        return len(self.text)


@dataclass(frozen=True)
class CorpusChapter:
    """A chapter that keeps its paragraphs and parent book identity."""

    book_id: str
    book_title: str
    chapter_index: int
    chapter_id: Optional[str]
    title: Optional[str]
    paragraphs: Tuple[CorpusParagraph, ...]

    @property
    def key(self) -> Tuple[str, int]:
        return (self.book_id, self.chapter_index)


@dataclass(frozen=True)
class CorpusBook:
    """A processed literary book and its preserved structure."""

    book_id: str
    title: str
    source_sha256: str
    processed_path: str
    processed_sha256: str
    chapters: Tuple[CorpusChapter, ...]

    @property
    def chapter_count(self) -> int:
        return len(self.chapters)

    @property
    def paragraph_count(self) -> int:
        return sum(len(chapter.paragraphs) for chapter in self.chapters)


@dataclass(frozen=True)
class LiteraryCorpus:
    """All processed books loaded from one external corpus directory."""

    books: Tuple[CorpusBook, ...]
    corpus_root: str
    manifest_path: Optional[str]
    manifest_sha256: Optional[str]
    excluded_role_counts: Dict[str, int] = field(default_factory=dict)

    @property
    def book_count(self) -> int:
        return len(self.books)

    @property
    def chapter_count(self) -> int:
        return sum(book.chapter_count for book in self.books)

    @property
    def paragraph_count(self) -> int:
        return sum(book.paragraph_count for book in self.books)

    def chapters(self) -> Tuple[CorpusChapter, ...]:
        return tuple(
            chapter for book in self.books for chapter in book.chapters
        )

    def paragraphs(self) -> Tuple[CorpusParagraph, ...]:
        return tuple(
            paragraph
            for chapter in self.chapters()
            for paragraph in chapter.paragraphs
        )

    def source_hashes(self) -> Dict[str, str]:
        return {book.book_id: book.source_sha256 for book in self.books}

    def processed_hashes(self) -> Dict[str, str]:
        return {book.book_id: book.processed_sha256 for book in self.books}


@dataclass(frozen=True)
class TokenSequence:
    """One causal training window with complete literary provenance."""

    sequence_id: int
    tokens: Tuple[int, ...]
    book_id: str
    book_title: str
    chapter_index: int
    chapter_id: Optional[str]
    chapter_title: Optional[str]
    paragraph_index: int
    paragraph_id: str
    kind: str
    original_text_length: int
    raw_text_length: Optional[int]
    paragraph_token_count: int
    window_index: int
    window_count: int
    tokenizer_id: str
    tokenizer_version: str
    packing_scope: str = "paragraph"
    paragraph_start_index: int = -1
    paragraph_end_index: int = -1

    @property
    def token_count(self) -> int:
        return len(self.tokens)

    @property
    def chapter_key(self) -> Tuple[str, int]:
        return (self.book_id, self.chapter_index)

    @property
    def resolved_paragraph_start_index(self) -> int:
        if self.paragraph_start_index >= 0:
            return self.paragraph_start_index
        return self.paragraph_index

    @property
    def resolved_paragraph_end_index(self) -> int:
        if self.paragraph_end_index >= 0:
            return self.paragraph_end_index
        return self.paragraph_index

    @property
    def is_partial_window(self) -> bool:
        return self.window_count > 1 and self.token_count < self.paragraph_token_count


@dataclass(frozen=True)
class DatasetSplit:
    """A named collection of encoded windows."""

    name: str
    sequences: Tuple[TokenSequence, ...]

    def __post_init__(self) -> None:
        if self.name not in SPLIT_NAMES:
            raise ValueError("Dataset split name must be one of {}.".format(SPLIT_NAMES))

    @property
    def sequence_count(self) -> int:
        return len(self.sequences)

    @property
    def token_count(self) -> int:
        return sum(sequence.token_count for sequence in self.sequences)

    @property
    def chapter_keys(self) -> frozenset:
        return frozenset(sequence.chapter_key for sequence in self.sequences)

    @property
    def book_ids(self) -> frozenset:
        return frozenset(sequence.book_id for sequence in self.sequences)

    @property
    def paragraph_keys(self) -> frozenset:
        return frozenset(
            (sequence.book_id, sequence.chapter_index, sequence.paragraph_index)
            for sequence in self.sequences
        )


@dataclass(frozen=True)
class PreparedDataset:
    """A fully described dataset that can be saved, loaded, and batched."""

    tokenizer: TokenizerReference
    config: DatasetConfig
    train: DatasetSplit
    validation: DatasetSplit
    corpus: Mapping[str, Any]
    statistics: Mapping[str, Any]
    root: Optional[Path] = None
    manifest: Optional[Mapping[str, Any]] = None

    def split(self, name: str) -> DatasetSplit:
        if name == "train":
            return self.train
        if name == "validation":
            return self.validation
        raise ValueError("Unknown dataset split {!r}.".format(name))

    @property
    def pad_token_id(self) -> int:
        return self.tokenizer.pad_token_id

    @property
    def sequence_count(self) -> int:
        return self.train.sequence_count + self.validation.sequence_count

    @property
    def token_count(self) -> int:
        return self.train.token_count + self.validation.token_count


def default_dataset_dir(
    corpus_dir: Union[str, Path], identifier: str = "bpe-2048"
) -> Path:
    """Return the external dataset directory for one tokenizer identifier."""
    return Path(corpus_dir).expanduser() / "datasets" / identifier


def _require_int(value: Any, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise DatasetError("{} must be an integer.".format(label))
    return value


def _canonical_json(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _integrity_entry(payload: Mapping[str, Any]) -> Dict[str, str]:
    return {
        "algorithm": "sha256",
        "digest": hashlib.sha256(_canonical_json(payload)).hexdigest(),
    }


def _verify_manifest_integrity(manifest: Mapping[str, Any]) -> None:
    integrity = manifest.get("integrity")
    if not isinstance(integrity, Mapping):
        raise DatasetError("Dataset manifest is missing its integrity object.")
    if integrity.get("algorithm") != "sha256":
        raise DatasetError("Unsupported dataset manifest integrity algorithm.")
    digest = integrity.get("digest")
    if not isinstance(digest, str) or len(digest) != 64:
        raise DatasetError("Dataset manifest integrity digest is malformed.")
    unsigned = {key: value for key, value in manifest.items() if key != "integrity"}
    expected = hashlib.sha256(_canonical_json(unsigned)).hexdigest()
    if digest != expected:
        raise DatasetError(
            "Dataset manifest integrity check failed; the manifest may be corrupted."
        )


def _pack_token_ids(token_ids: Iterable[int]) -> bytes:
    values = array("I", token_ids)
    if values.itemsize != TOKEN_BYTES:
        raise DatasetError(
            "This platform cannot represent token IDs as 4-byte unsigned integers."
        )
    if sys.byteorder != "little":
        values.byteswap()
    return values.tobytes()


def _unpack_token_ids(data: bytes, label: str) -> Tuple[int, ...]:
    if len(data) % TOKEN_BYTES:
        raise DatasetError(
            "{} size {} is not a multiple of {} bytes.".format(
                label, len(data), TOKEN_BYTES
            )
        )
    values = array("I")
    values.frombytes(data)
    if values.itemsize != TOKEN_BYTES:
        raise DatasetError(
            "This platform cannot read 4-byte unsigned token IDs reliably."
        )
    if sys.byteorder != "little":
        values.byteswap()
    return tuple(int(value) for value in values)


def _write_bytes_atomic(path: Union[str, Path], payload: bytes) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".{}-".format(destination.name),
        suffix=".tmp",
        dir=str(destination.parent),
    )
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(payload)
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


def _sequence_record(sequence: TokenSequence, token_offset: int) -> Dict[str, Any]:
    record = {
        "sequence_id": sequence.sequence_id,
        "tokens_offset": token_offset,
        "token_count": sequence.token_count,
        "book_id": sequence.book_id,
        "book_title": sequence.book_title,
        "chapter_index": sequence.chapter_index,
        "chapter_id": sequence.chapter_id,
        "chapter_title": sequence.chapter_title,
        "paragraph_index": sequence.paragraph_index,
        "paragraph_id": sequence.paragraph_id,
        "kind": sequence.kind,
        "original_text_length": sequence.original_text_length,
        "raw_text_length": sequence.raw_text_length,
        "paragraph_token_count": sequence.paragraph_token_count,
        "window_index": sequence.window_index,
        "window_count": sequence.window_count,
        "tokenizer_id": sequence.tokenizer_id,
        "tokenizer_version": sequence.tokenizer_version,
    }
    if sequence.packing_scope == "chapter":
        record["packing_scope"] = "chapter"
        record["paragraph_start_index"] = sequence.resolved_paragraph_start_index
        record["paragraph_end_index"] = sequence.resolved_paragraph_end_index
    return record


def _manifest_format_version(config: DatasetConfig) -> int:
    if config.packing_scope == "chapter":
        return DATASET_FORMAT_VERSION_CHAPTER
    return DATASET_FORMAT_VERSION


def _tokenizer_sep_token_id(tokenizer: TokenizerReference) -> int:
    return tokenizer.special_token_id(SEP_TOKEN_TEXT)


def _validate_chapter_separator_preparation(
    preparation: Mapping[str, Any], tokenizer: TokenizerReference
) -> int:
    """Return the tokenizer SEP ID after verifying manifest separator fields."""
    expected_id = _tokenizer_sep_token_id(tokenizer)
    recorded_token = preparation.get("paragraph_separator_token")
    if recorded_token != SEP_TOKEN_TEXT:
        raise DatasetError(
            "sequence_preparation.paragraph_separator_token must be {!r}; "
            "got {!r}.".format(SEP_TOKEN_TEXT, recorded_token)
        )
    recorded_id = preparation.get("paragraph_separator_token_id")
    if not isinstance(recorded_id, int) or isinstance(recorded_id, bool):
        raise DatasetError(
            "sequence_preparation.paragraph_separator_token_id must be an integer."
        )
    if recorded_id != expected_id:
        raise DatasetError(
            "sequence_preparation.paragraph_separator_token_id is {}; "
            "tokenizer SEP is {}.".format(recorded_id, expected_id)
        )
    stored_sequences = preparation.get("special_tokens_in_stored_sequences")
    if stored_sequences != [SEP_TOKEN_TEXT]:
        raise DatasetError(
            "sequence_preparation.special_tokens_in_stored_sequences must be "
            "[{!r}].".format(SEP_TOKEN_TEXT)
        )
    return expected_id


def _allowed_stored_special_token_ids(
    packing_scope: str,
    tokenizer: TokenizerReference,
    preparation: Optional[Mapping[str, Any]] = None,
) -> frozenset:
    if packing_scope != "chapter":
        return frozenset()
    if preparation is not None:
        sep_id = _validate_chapter_separator_preparation(preparation, tokenizer)
    else:
        sep_id = _tokenizer_sep_token_id(tokenizer)
    return frozenset({sep_id})


def _records_payload(sequences: Sequence[TokenSequence]) -> bytes:
    lines: List[str] = []
    offset = 0
    for sequence in sequences:
        lines.append(
            json.dumps(
                _sequence_record(sequence, offset),
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
        )
        offset += sequence.token_count
    return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")


def _split_manifest_entry(
    split: DatasetSplit, tokens_sha256: str, records_sha256: str
) -> Dict[str, Any]:
    return {
        "tokens_file": "{}/{}".format(split.name, TOKENS_FILENAME),
        "records_file": "{}/{}".format(split.name, RECORDS_FILENAME),
        "tokens_sha256": tokens_sha256,
        "records_sha256": records_sha256,
        "sequence_count": split.sequence_count,
        "token_count": split.token_count,
    }


def save_prepared_dataset(
    dataset: PreparedDataset,
    dataset_dir: Union[str, Path],
    *,
    overwrite: bool = False,
    created_at_utc: Optional[str] = None,
) -> Path:
    """Atomically write a prepared dataset and return its manifest path."""
    root = Path(dataset_dir).expanduser()
    manifest_path = root / MANIFEST_FILENAME
    if root.exists() and any(root.iterdir()) and not overwrite:
        raise DatasetError(
            "Dataset directory is not empty: {}. Pass --overwrite after reviewing "
            "the existing dataset.".format(root)
        )

    root.mkdir(parents=True, exist_ok=True)
    split_entries: Dict[str, Any] = {}
    for split in (dataset.train, dataset.validation):
        split_dir = root / split.name
        split_dir.mkdir(parents=True, exist_ok=True)
        tokens_path = split_dir / TOKENS_FILENAME
        records_path = split_dir / RECORDS_FILENAME
        _write_bytes_atomic(
            tokens_path,
            _pack_token_ids(
                token_id
                for sequence in split.sequences
                for token_id in sequence.tokens
            ),
        )
        _write_bytes_atomic(records_path, _records_payload(split.sequences))
        split_entries[split.name] = _split_manifest_entry(
            split,
            sha256_file(tokens_path),
            sha256_file(records_path),
        )

    config = dataset.config
    format_version = _manifest_format_version(config)
    sequence_preparation: Dict[str, Any] = {
        "context_length": config.context_length,
        "window_tokens": config.window_tokens,
        "window_strategy": config.window_strategy,
        "packing_scope": config.packing_scope,
        "min_sequence_tokens": 2,
        "padding_policy": "right_pad_to_longest_row_with_loss_mask",
        "pad_token_id": dataset.pad_token_id,
        "pad_token": PAD_TOKEN_TEXT,
    }
    if config.packing_scope == "chapter":
        sep_token_id = _tokenizer_sep_token_id(dataset.tokenizer)
        sequence_preparation.update(
            {
                "paragraph_separator_token": SEP_TOKEN_TEXT,
                "paragraph_separator_token_id": sep_token_id,
                "special_tokens_in_stored_sequences": [SEP_TOKEN_TEXT],
                "special_tokens_in_text": False,
            }
        )
    else:
        sequence_preparation["special_tokens_in_text"] = False
    manifest: Dict[str, Any] = {
        "format": DATASET_FORMAT_NAME,
        "format_version": format_version,
        "created_at_utc": created_at_utc or utc_now_iso(),
        "tokenizer": dataset.tokenizer.to_dict(),
        "corpus": dict(dataset.corpus),
        "sequence_preparation": sequence_preparation,
        "split": {
            "strategy": config.split_strategy,
            "seed": config.seed,
            "validation_fraction": float(config.validation_fraction),
            "train": dataset.statistics.get("split_assignments", {}).get(
                "train", {}
            ),
            "validation": dataset.statistics.get("split_assignments", {}).get(
                "validation", {}
            ),
        },
        "splits": split_entries,
        "statistics": dict(dataset.statistics),
    }
    dataset_id_payload = {
        "tokenizer_sha256": dataset.tokenizer.sha256,
        "source_hashes": dataset.corpus.get("source_hashes", {}),
        "sequence_preparation": manifest["sequence_preparation"],
        "split": {
            "strategy": config.split_strategy,
            "seed": config.seed,
            "validation_fraction": float(config.validation_fraction),
            "train": manifest["split"]["train"],
            "validation": manifest["split"]["validation"],
        },
    }
    manifest["dataset_id"] = hashlib.sha256(
        _canonical_json(dataset_id_payload)
    ).hexdigest()
    manifest["integrity"] = _integrity_entry(manifest)
    write_json_atomic(manifest_path, manifest)
    return manifest_path


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise DatasetError("{} is not valid UTF-8: {}.".format(path, exc.reason)) from exc
    records: List[Dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line, object_pairs_hook=_reject_duplicate_keys)
        except json.JSONDecodeError as exc:
            raise DatasetError(
                "{} line {} is not valid JSON: {}.".format(
                    path, line_number, exc.msg
                )
            ) from exc
        if not isinstance(record, Mapping):
            raise DatasetError(
                "{} line {} must be a JSON object.".format(path, line_number)
            )
        records.append(dict(record))
    return records


def _reject_duplicate_keys(pairs: Any) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise DatasetError("JSON contains duplicate key {!r}.".format(key))
        result[key] = value
    return result


def _safe_artifact_path(root: Path, relative: Any, label: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise DatasetError("{} must be a non-empty relative path.".format(label))
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise DatasetError(
            "{} escapes the dataset directory: {!r}.".format(label, relative)
        ) from exc
    return candidate


def _load_split(
    root: Path,
    name: str,
    entry: Mapping[str, Any],
    tokenizer: TokenizerReference,
    window_tokens: int,
    *,
    packing_scope: str,
    allowed_stored_special_ids: frozenset,
) -> DatasetSplit:
    if not isinstance(entry, Mapping):
        raise DatasetError("splits.{} must be an object.".format(name))
    tokens_path = _safe_artifact_path(
        root, entry.get("tokens_file"), "splits.{}.tokens_file".format(name)
    )
    records_path = _safe_artifact_path(
        root, entry.get("records_file"), "splits.{}.records_file".format(name)
    )
    for path, expected_key, label in (
        (tokens_path, "tokens_sha256", "tokens"),
        (records_path, "records_sha256", "records"),
    ):
        if not path.is_file():
            raise DatasetError("{} file is missing: {}.".format(label, path))
        expected = entry.get(expected_key)
        actual = sha256_file(path)
        if expected != actual:
            raise DatasetError(
                "{} {} hash mismatch: manifest records {}, file is {}.".format(
                    name, label, expected, actual
                )
            )

    raw_tokens = tokens_path.read_bytes()
    token_values = _unpack_token_ids(raw_tokens, str(tokens_path))
    records = _read_jsonl(records_path)
    if len(records) != entry.get("sequence_count"):
        raise DatasetError(
            "{} sequence count does not match the manifest ({} vs {}).".format(
                name, len(records), entry.get("sequence_count")
            )
        )
    if len(token_values) != entry.get("token_count"):
        raise DatasetError(
            "{} token count does not match the manifest ({} vs {}).".format(
                name, len(token_values), entry.get("token_count")
            )
        )

    special_ids = tokenizer.special_token_ids
    sequences: List[TokenSequence] = []
    expected_offset = 0
    for index, record in enumerate(records):
        required = (
            "sequence_id",
            "tokens_offset",
            "token_count",
            "book_id",
            "book_title",
            "chapter_index",
            "chapter_id",
            "chapter_title",
            "paragraph_index",
            "paragraph_id",
            "kind",
            "original_text_length",
            "raw_text_length",
            "paragraph_token_count",
            "window_index",
            "window_count",
            "tokenizer_id",
            "tokenizer_version",
        )
        missing = [key for key in required if key not in record]
        if missing:
            raise DatasetError(
                "{} record {} is missing fields: {}.".format(
                    name, index, ", ".join(missing)
                )
            )
        sequence_id = _require_int(record["sequence_id"], "sequence_id")
        if sequence_id != index:
            raise DatasetError(
                "{} record {} has non-contiguous sequence_id {}.".format(
                    name, index, sequence_id
                )
            )
        offset = _require_int(record["tokens_offset"], "tokens_offset")
        count = _require_int(record["token_count"], "token_count")
        paragraph_count = _require_int(
            record["paragraph_token_count"], "paragraph_token_count"
        )
        window_index = _require_int(record["window_index"], "window_index")
        window_count = _require_int(record["window_count"], "window_count")
        if offset != expected_offset:
            raise DatasetError(
                "{} record {} has tokens_offset {}, expected {}.".format(
                    name, index, offset, expected_offset
                )
            )
        if count < 2 or count > window_tokens:
            raise DatasetError(
                "{} record {} has an invalid token_count {}; expected 2-{}.".format(
                    name, index, count, window_tokens
                )
            )
        if paragraph_count < count:
            raise DatasetError(
                "{} record {} token_count exceeds paragraph_token_count.".format(
                    name, index
                )
            )
        if window_count < 1 or not 0 <= window_index < window_count:
            raise DatasetError(
                "{} record {} has an invalid window index {}/{}.".format(
                    name, index, window_index, window_count
                )
            )
        token_ids = token_values[offset : offset + count]
        if len(token_ids) != count:
            raise DatasetError(
                "{} record {} points beyond the token file.".format(name, index)
            )
        for token_id in token_ids:
            if token_id >= tokenizer.vocab_size:
                raise DatasetError(
                    "{} record {} contains token ID {} outside vocabulary 0-{}.".format(
                        name, index, token_id, tokenizer.vocab_size - 1
                    )
                )
            if token_id in special_ids and token_id not in allowed_stored_special_ids:
                raise DatasetError(
                    "{} record {} contains reserved special-token ID {} in text.".format(
                        name, index, token_id
                    )
                )
        if record["tokenizer_id"] != tokenizer.identifier or str(
            record["tokenizer_version"]
        ) != tokenizer.version:
            raise DatasetError(
                "{} record {} references a different tokenizer.".format(name, index)
            )
        for field_name in (
            "book_id",
            "book_title",
            "paragraph_id",
            "kind",
            "tokenizer_id",
        ):
            if not isinstance(record[field_name], str):
                raise DatasetError(
                    "{} record {} field {} must be a string.".format(
                        name, index, field_name
                    )
                )
        for field_name in (
            "chapter_index",
            "paragraph_index",
            "original_text_length",
        ):
            _require_int(record[field_name], field_name)
        chapter_index_value = _require_int(record["chapter_index"], "chapter_index")
        paragraph_index_value = _require_int(
            record["paragraph_index"], "paragraph_index"
        )
        original_text_length_value = _require_int(
            record["original_text_length"], "original_text_length"
        )
        if record["chapter_id"] is not None and not isinstance(
            record["chapter_id"], str
        ):
            raise DatasetError(
                "{} record {} chapter_id must be a string or null.".format(name, index)
            )
        if record["chapter_title"] is not None and not isinstance(
            record["chapter_title"], str
        ):
            raise DatasetError(
                "{} record {} chapter_title must be a string or null.".format(
                    name, index
                )
            )
        raw_text_length_value = None
        if record["raw_text_length"] is not None:
            raw_text_length_value = _require_int(
                record["raw_text_length"], "raw_text_length"
            )
        record_packing_scope = str(record.get("packing_scope", packing_scope))
        if record_packing_scope not in PACKING_SCOPES:
            raise DatasetError(
                "{} record {} has invalid packing_scope {!r}.".format(
                    name, index, record_packing_scope
                )
            )
        paragraph_start_index = paragraph_index_value
        paragraph_end_index = paragraph_index_value
        if "paragraph_start_index" in record:
            paragraph_start_index = _require_int(
                record["paragraph_start_index"], "paragraph_start_index"
            )
        if "paragraph_end_index" in record:
            paragraph_end_index = _require_int(
                record["paragraph_end_index"], "paragraph_end_index"
            )
        sequences.append(
            TokenSequence(
                sequence_id=index,
                tokens=token_ids,
                book_id=record["book_id"],
                book_title=record["book_title"],
                chapter_index=chapter_index_value,
                chapter_id=record["chapter_id"],
                chapter_title=record["chapter_title"],
                paragraph_index=paragraph_index_value,
                paragraph_id=record["paragraph_id"],
                kind=record["kind"],
                original_text_length=original_text_length_value,
                raw_text_length=raw_text_length_value,
                paragraph_token_count=paragraph_count,
                window_index=window_index,
                window_count=window_count,
                tokenizer_id=record["tokenizer_id"],
                tokenizer_version=str(record["tokenizer_version"]),
                packing_scope=record_packing_scope,
                paragraph_start_index=paragraph_start_index,
                paragraph_end_index=paragraph_end_index,
            )
        )
        expected_offset += count
    if expected_offset != len(token_values):
        raise DatasetError(
            "{} records account for {} tokens, but the file contains {}.".format(
                name, expected_offset, len(token_values)
            )
        )
    _validate_sequence_groups(
        name,
        sequences,
        window_tokens,
        packing_scope=packing_scope,
    )
    return DatasetSplit(name=name, sequences=tuple(sequences))


def _validate_disjoint_windows(
    name: str,
    key: Tuple[Any, ...],
    ordered: Sequence[TokenSequence],
    window_tokens: int,
    source_token_count: int,
    *,
    unit_label: str,
) -> None:
    window_count = ordered[0].window_count
    if [sequence.window_index for sequence in ordered] != list(range(window_count)):
        raise DatasetError(
            "{} {} {} has incomplete or duplicate windows.".format(
                name, unit_label, key
            )
        )
    if any(sequence.window_count != window_count for sequence in ordered):
        raise DatasetError(
            "{} {} {} has inconsistent window counts.".format(name, unit_label, key)
        )
    for sequence in ordered[:-1]:
        if sequence.token_count != window_tokens:
            raise DatasetError(
                "{} {} {} has a non-final window of {} tokens; expected {}.".format(
                    name, unit_label, key, sequence.token_count, window_tokens
                )
            )
    total = sum(sequence.token_count for sequence in ordered)
    if not 0 <= source_token_count - total <= 1:
        raise DatasetError(
            "{} {} {} windows cover {} of {} tokens; only a "
            "single-token tail may be omitted.".format(
                name, unit_label, key, total, source_token_count
            )
        )


def _validate_sequence_groups(
    name: str,
    sequences: Sequence[TokenSequence],
    window_tokens: int,
    *,
    packing_scope: str,
) -> None:
    """Reject records that cannot come from disjoint prepared windows."""
    if packing_scope == "chapter":
        order = [
            (sequence.book_id, sequence.chapter_index, sequence.window_index)
            for sequence in sequences
        ]
        if order != sorted(order) or len(set(order)) != len(order):
            raise DatasetError(
                "{} records are not in deterministic chapter/window order.".format(
                    name
                )
            )
        groups: Dict[Tuple[str, int], List[TokenSequence]] = {}
        for sequence in sequences:
            groups.setdefault((sequence.book_id, sequence.chapter_index), []).append(
                sequence
            )
        for key, group in groups.items():
            ordered = sorted(group, key=lambda item: item.window_index)
            reference = ordered[0]
            for attribute in (
                "book_title",
                "chapter_id",
                "chapter_title",
                "paragraph_token_count",
                "tokenizer_id",
                "tokenizer_version",
            ):
                if any(
                    getattr(sequence, attribute) != getattr(reference, attribute)
                    for sequence in ordered
                ):
                    raise DatasetError(
                        "{} chapter {} has inconsistent {} metadata.".format(
                            name, key, attribute
                        )
                    )
            _validate_disjoint_windows(
                name,
                key,
                ordered,
                window_tokens,
                reference.paragraph_token_count,
                unit_label="chapter",
            )
        return

    order = [
        (
            sequence.book_id,
            sequence.chapter_index,
            sequence.paragraph_index,
            sequence.window_index,
        )
        for sequence in sequences
    ]
    if order != sorted(order) or len(set(order)) != len(order):
        raise DatasetError(
            "{} records are not in deterministic paragraph/window order.".format(name)
        )

    groups = {}
    for sequence in sequences:
        groups.setdefault(
            (sequence.book_id, sequence.chapter_index, sequence.paragraph_index),
            [],
        ).append(sequence)

    for key, group in groups.items():
        ordered = sorted(group, key=lambda item: item.window_index)
        reference = ordered[0]
        for attribute in (
            "book_title",
            "chapter_id",
            "chapter_title",
            "paragraph_id",
            "kind",
            "original_text_length",
            "raw_text_length",
            "paragraph_token_count",
            "tokenizer_id",
            "tokenizer_version",
        ):
            if any(
                getattr(sequence, attribute) != getattr(reference, attribute)
                for sequence in ordered
            ):
                raise DatasetError(
                    "{} paragraph {} has inconsistent {} metadata.".format(
                        name, key, attribute
                    )
                )
        _validate_disjoint_windows(
            name,
            key,
            ordered,
            window_tokens,
            reference.paragraph_token_count,
            unit_label="paragraph",
        )


def _validate_no_leakage(train: DatasetSplit, validation: DatasetSplit, strategy: str) -> None:
    chapter_overlap = train.chapter_keys.intersection(validation.chapter_keys)
    if chapter_overlap:
        raise DatasetError(
            "Chapter leakage between train and validation: {}.".format(
                sorted(chapter_overlap)[:5]
            )
        )
    if strategy == "book":
        book_overlap = train.book_ids.intersection(validation.book_ids)
        if book_overlap:
            raise DatasetError(
                "Book leakage between train and validation: {}.".format(
                    sorted(book_overlap)
                )
            )


def load_prepared_dataset(
    dataset_dir: Union[str, Path],
    *,
    verify_tokenizer: bool = True,
    tokenizer_path: Optional[Union[str, Path]] = None,
) -> PreparedDataset:
    """Load a prepared dataset, validating manifest and artifact integrity."""
    root = Path(dataset_dir).expanduser()
    manifest_path = root / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise DatasetError(
            "Dataset manifest does not exist: {}. Run prepare-dataset first.".format(
                manifest_path
            )
        )
    try:
        manifest = read_json(manifest_path)
    except CorpusError as exc:
        raise DatasetError(str(exc)) from exc
    if not isinstance(manifest, Mapping):
        raise DatasetError("Dataset manifest must be a JSON object.")
    if manifest.get("format") != DATASET_FORMAT_NAME:
        raise DatasetError(
            "Unsupported dataset format {!r}; expected {!r}.".format(
                manifest.get("format"), DATASET_FORMAT_NAME
            )
        )
    if manifest.get("format_version") not in SUPPORTED_DATASET_FORMAT_VERSIONS:
        raise DatasetError(
            "Unsupported dataset format version {!r}; expected one of {}.".format(
                manifest.get("format_version"), SUPPORTED_DATASET_FORMAT_VERSIONS
            )
        )
    _verify_manifest_integrity(manifest)

    try:
        tokenizer = TokenizerReference.from_dict(manifest["tokenizer"])
        preparation = manifest["sequence_preparation"]
        split_info = manifest["split"]
        split_entries = manifest["splits"]
        statistics = manifest["statistics"]
        corpus = manifest["corpus"]
    except KeyError as exc:
        raise DatasetError(
            "Dataset manifest is missing required section {!r}.".format(exc.args[0])
        ) from exc
    if not isinstance(preparation, Mapping):
        raise DatasetError("sequence_preparation must be an object.")
    if not isinstance(split_info, Mapping):
        raise DatasetError("split must be an object.")
    if not isinstance(split_entries, Mapping):
        raise DatasetError("splits must be an object.")
    if not isinstance(statistics, Mapping):
        raise DatasetError("statistics must be an object.")
    if not isinstance(corpus, Mapping):
        raise DatasetError("corpus must be an object.")

    packing_scope = str(preparation.get("packing_scope", "paragraph"))
    if packing_scope not in PACKING_SCOPES:
        raise DatasetError(
            "sequence_preparation.packing_scope must be one of {}.".format(
                ", ".join(PACKING_SCOPES)
            )
        )
    config = DatasetConfig(
        context_length=_require_int(
            preparation.get("context_length"), "sequence_preparation.context_length"
        ),
        split_strategy=str(split_info.get("strategy")),
        validation_fraction=float(split_info.get("validation_fraction")),
        seed=_require_int(split_info.get("seed"), "split.seed"),
        window_strategy=str(preparation.get("window_strategy")),
        packing_scope=packing_scope,
    )
    allowed_stored_special_ids = _allowed_stored_special_token_ids(
        config.packing_scope, tokenizer, preparation
    )
    if _require_int(
        preparation.get("window_tokens"), "sequence_preparation.window_tokens"
    ) != config.window_tokens:
        raise DatasetError("window_tokens does not match context_length + 1.")
    if preparation.get("pad_token_id") != tokenizer.pad_token_id:
        raise DatasetError("Manifest padding token does not match the tokenizer.")

    train = _load_split(
        root,
        "train",
        split_entries.get("train"),
        tokenizer,
        config.window_tokens,
        packing_scope=config.packing_scope,
        allowed_stored_special_ids=allowed_stored_special_ids,
    )
    validation = _load_split(
        root,
        "validation",
        split_entries.get("validation"),
        tokenizer,
        config.window_tokens,
        packing_scope=config.packing_scope,
        allowed_stored_special_ids=allowed_stored_special_ids,
    )
    _validate_no_leakage(train, validation, config.split_strategy)
    if not train.sequences or not validation.sequences:
        raise DatasetError("Both training and validation splits must contain sequences.")

    if verify_tokenizer:
        selected_path = (
            Path(tokenizer_path).expanduser()
            if tokenizer_path is not None
            else Path(tokenizer.path).expanduser()
        )
        if not selected_path.is_file():
            raise DatasetError(
                "Tokenizer file recorded by the dataset is missing: {}. "
                "Pass tokenizer_path or load with verify_tokenizer=False.".format(
                    selected_path
                )
            )
        actual_hash = sha256_file(selected_path)
        if actual_hash != tokenizer.sha256:
            raise DatasetError(
                "Tokenizer hash mismatch: dataset records {}, file is {}.".format(
                    tokenizer.sha256, actual_hash
                )
            )

    dataset = PreparedDataset(
        tokenizer=tokenizer,
        config=config,
        train=train,
        validation=validation,
        corpus=dict(corpus),
        statistics=dict(statistics),
        root=root,
        manifest=manifest,
    )
    if dataset.statistics.get("train_tokens") != train.token_count:
        raise DatasetError("Manifest train token count does not match train records.")
    if dataset.statistics.get("validation_tokens") != validation.token_count:
        raise DatasetError(
            "Manifest validation token count does not match validation records."
        )
    if dataset.statistics.get("train_sequences") != train.sequence_count:
        raise DatasetError("Manifest train sequence count does not match train records.")
    if dataset.statistics.get("validation_sequences") != validation.sequence_count:
        raise DatasetError(
            "Manifest validation sequence count does not match validation records."
        )

    assignments = dataset.statistics.get("split_assignments")
    if not isinstance(assignments, Mapping):
        raise DatasetError("Manifest statistics are missing split assignments.")
    for name, split in (("train", train), ("validation", validation)):
        entry = assignments.get(name)
        if not isinstance(entry, Mapping):
            raise DatasetError(
                "Manifest split_assignments.{} is missing or malformed.".format(name)
            )
        chapters = entry.get("chapters")
        if not isinstance(chapters, list):
            raise DatasetError(
                "Manifest split_assignments.{}.chapters must be an array.".format(
                    name
                )
            )
        assigned_keys = set()
        for item in chapters:
            if not isinstance(item, Mapping):
                raise DatasetError(
                    "Manifest split_assignments.{}.chapters entries must be objects.".format(
                        name
                    )
                )
            book_id = item.get("book_id")
            chapter_index = item.get("chapter_index")
            if (
                not isinstance(book_id, str)
                or not isinstance(chapter_index, int)
                or isinstance(chapter_index, bool)
            ):
                raise DatasetError(
                    "Manifest split_assignments.{}.chapters contains an invalid key.".format(
                        name
                    )
                )
            assigned_keys.add((book_id, chapter_index))
        if assigned_keys != set(split.chapter_keys):
            raise DatasetError(
                "Manifest {} chapter assignments do not match the stored split.".format(
                    name
                )
            )
        if entry.get("sequence_count") != split.sequence_count:
            raise DatasetError(
                "Manifest {} assignment sequence count does not match the split.".format(
                    name
                )
            )
        if entry.get("token_count") != split.token_count:
            raise DatasetError(
                "Manifest {} assignment token count does not match the split.".format(
                    name
                )
            )
    return dataset
