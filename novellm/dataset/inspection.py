"""Dataset statistics, readable summaries, and integrity validation."""

from __future__ import annotations

from pathlib import Path
from statistics import mean, median
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

from novellm.corpus.io import sha256_file
from novellm.dataset.dataset import (
    DATASET_FORMAT_NAME,
    DATASET_FORMAT_VERSION,
    DatasetConfig,
    DatasetError,
    DatasetSplit,
    LiteraryCorpus,
    PreparedDataset,
    TokenizerReference,
)

_MAX_HISTOGRAM_EDGES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)


def _histogram(values: Sequence[int]) -> Dict[str, int]:
    labels = [
        "<1",
        "1",
        "2-3",
        "4-7",
        "8-15",
        "16-31",
        "32-63",
        "64-127",
        "128-255",
        "256-511",
        "512-1023",
        "1024+",
    ]
    counts = {label: 0 for label in labels}

    def bucket(value: int) -> str:
        if value < 1:
            return "<1"
        if value == 1:
            return "1"
        for lower, upper in zip(_MAX_HISTOGRAM_EDGES, _MAX_HISTOGRAM_EDGES[1:]):
            if lower <= value < upper:
                return "{}-{}".format(lower, upper - 1)
        if value < 1024:
            return "512-1023"
        return "1024+"

    for value in values:
        counts[bucket(int(value))] += 1
    return {label: counts[label] for label in labels if counts[label]}


def length_summary(values: Iterable[int]) -> Dict[str, Any]:
    """Return count, min/max/mean/median/percentiles, and a histogram."""
    ordered = sorted(int(value) for value in values)
    if not ordered:
        return {
            "count": 0,
            "minimum": None,
            "maximum": None,
            "mean": None,
            "median": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "histogram": {},
        }

    def percentile(fraction: float) -> int:
        index = int(round((len(ordered) - 1) * fraction))
        return ordered[index]

    return {
        "count": len(ordered),
        "minimum": ordered[0],
        "maximum": ordered[-1],
        "mean": round(mean(ordered), 4),
        "median": float(median(ordered)),
        "p90": percentile(0.90),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "histogram": _histogram(ordered),
    }


def _split_paragraphs(
    corpus: LiteraryCorpus, chapter_keys: frozenset
) -> List[Any]:
    return [
        paragraph
        for chapter in corpus.chapters()
        if chapter.key in chapter_keys
        for paragraph in chapter.paragraphs
    ]


def _book_chapter_assignments(
    corpus: LiteraryCorpus, split: DatasetSplit
) -> Dict[str, Any]:
    chapter_keys = split.chapter_keys
    books = []
    for book in corpus.books:
        chapters = [
            {
                "book_id": chapter.book_id,
                "chapter_index": chapter.chapter_index,
                "chapter_id": chapter.chapter_id,
                "title": chapter.title,
            }
            for chapter in book.chapters
            if chapter.key in chapter_keys
        ]
        if chapters:
            books.append(
                {
                    "book_id": book.book_id,
                    "title": book.title,
                    "chapters": chapters,
                }
            )
    return {
        "book_ids": sorted(split.book_ids),
        "books": books,
        "chapter_count": len(chapter_keys),
        "chapters": [
            {"book_id": book_id, "chapter_index": chapter_index}
            for book_id, chapter_index in sorted(chapter_keys)
        ],
        "paragraph_count": sum(
            1
            for chapter in corpus.chapters()
            if chapter.key in chapter_keys
            for _ in chapter.paragraphs
            if not _.is_empty
        ),
        "sequence_count": split.sequence_count,
        "token_count": split.token_count,
    }


def compute_dataset_statistics(
    corpus: LiteraryCorpus,
    train: DatasetSplit,
    validation: DatasetSplit,
    config: DatasetConfig,
    tokenizer: TokenizerReference,
    dropped_counts: Mapping[str, int],
) -> Dict[str, Any]:
    """Compute deterministic statistics without storing any novel text."""
    paragraphs = list(corpus.paragraphs())
    nonempty = [paragraph for paragraph in paragraphs if not paragraph.is_empty]
    token_lengths = [
        len(paragraph.token_ids or ()) for paragraph in nonempty
    ]
    character_lengths = [len(paragraph.text) for paragraph in nonempty]
    empty_count = len(paragraphs) - len(nonempty)

    train_paragraphs = _split_paragraphs(corpus, train.chapter_keys)
    validation_paragraphs = _split_paragraphs(
        corpus, validation.chapter_keys
    )
    train_token_lengths = [
        len(paragraph.token_ids or ())
        for paragraph in train_paragraphs
        if not paragraph.is_empty
    ]
    validation_token_lengths = [
        len(paragraph.token_ids or ())
        for paragraph in validation_paragraphs
        if not paragraph.is_empty
    ]

    total_tokens = sum(token_lengths)
    assigned_tokens = train.token_count + validation.token_count
    separator_tokens_inserted = int(
        dropped_counts.get("separator_tokens_inserted", 0)
    )
    packed_tokens = total_tokens + separator_tokens_inserted
    if config.packing_scope == "chapter":
        dropped_tokens = packed_tokens - assigned_tokens
    else:
        dropped_tokens = total_tokens - assigned_tokens
    reported_drops = (
        int(dropped_counts.get("dropped_single_token_tokens", 0))
        + int(dropped_counts.get("dropped_tail_tokens", 0))
    )
    if dropped_tokens != reported_drops:
        raise DatasetError(
            "Dropped-token accounting mismatch: {} unassigned tokens but {} "
            "reported drops.".format(dropped_tokens, reported_drops)
        )

    short_context = [
        length for length in token_lengths if length < config.context_length
    ]
    short_window = [
        length for length in token_lengths if length < config.window_tokens
    ]
    train_short = [
        length for length in train_token_lengths if length < config.context_length
    ]
    validation_short = [
        length
        for length in validation_token_lengths
        if length < config.context_length
    ]

    statistics: Dict[str, Any] = {
        "books_processed": corpus.book_count,
        "chapters_processed": corpus.chapter_count,
        "paragraphs_processed": len(paragraphs),
        "empty_paragraphs": empty_count,
        "nonempty_paragraphs": len(nonempty),
        "tokenizer_vocabulary_size": tokenizer.vocab_size,
        "tokenizer_identifier": tokenizer.identifier,
        "tokenizer_sha256": tokenizer.sha256,
        "tokenizer_algorithm_version": tokenizer.algorithm_version,
        "total_tokens": total_tokens,
        "train_tokens": train.token_count,
        "validation_tokens": validation.token_count,
        "assigned_tokens": assigned_tokens,
        "dropped_tokens": dropped_tokens,
        "train_sequences": train.sequence_count,
        "validation_sequences": validation.sequence_count,
        "total_sequences": train.sequence_count + validation.sequence_count,
        "windows_generated": train.sequence_count + validation.sequence_count,
        "dropped_single_token_tokens": int(
            dropped_counts.get("dropped_single_token_tokens", 0)
        ),
        "single_token_paragraphs": int(
            dropped_counts.get("single_token_paragraphs", 0)
        ),
        "dropped_tail_tokens": int(dropped_counts.get("dropped_tail_tokens", 0)),
        "paragraphs_with_dropped_tail": int(
            dropped_counts.get("paragraphs_with_dropped_tail", 0)
        ),
        "separator_tokens_inserted": separator_tokens_inserted,
        "packed_tokens": packed_tokens,
        "packing_scope": config.packing_scope,
        "single_token_chapters": int(dropped_counts.get("single_token_chapters", 0)),
        "chapters_with_dropped_tail": int(
            dropped_counts.get("chapters_with_dropped_tail", 0)
        ),
        "paragraphs_shorter_than_context_length": len(short_context),
        "paragraphs_shorter_than_window": len(short_window),
        "train_paragraphs_shorter_than_context_length": len(train_short),
        "validation_paragraphs_shorter_than_context_length": len(validation_short),
        "paragraph_character_length": length_summary(character_lengths),
        "paragraph_token_length": length_summary(token_lengths),
        "train_paragraph_token_length": length_summary(train_token_lengths),
        "validation_paragraph_token_length": length_summary(
            validation_token_lengths
        ),
        "sequence_token_length": length_summary(
            sequence.token_count
            for sequence in train.sequences + validation.sequences
        ),
        "context_length": config.context_length,
        "window_tokens": config.window_tokens,
        "window_strategy": config.window_strategy,
        "split_strategy": config.split_strategy,
        "split_seed": config.seed,
        "validation_fraction": float(config.validation_fraction),
        "source_hashes": corpus.source_hashes(),
        "processed_file_hashes": corpus.processed_hashes(),
        "tokenizer": tokenizer.to_dict(),
        "split_assignments": {
            "train": _book_chapter_assignments(corpus, train),
            "validation": _book_chapter_assignments(corpus, validation),
        },
        "counting_conventions": {
            "paragraphs_processed": (
                "All source paragraphs, including empty paragraphs, in the "
                "loaded processed books."
            ),
            "empty_paragraphs": (
                "Paragraphs whose text is empty or whitespace-only. They encode "
                "to no training example and are reported, never silently used."
            ),
            "total_tokens": (
                "Sum of independently encoded token counts for all non-empty "
                "paragraphs, before windowing."
            ),
            "train_tokens": (
                "Sum of stored token counts in train windows. Disjoint windows "
                "cover each assigned paragraph once, except reported tail drops."
            ),
            "validation_tokens": "Same convention as train_tokens for validation.",
            "dropped_tokens": (
                "For paragraph packing: total_tokens minus assigned_tokens. For "
                "chapter packing: packed_tokens (paragraph tokens plus inserted "
                "separator tokens) minus assigned_tokens. Reported drops are "
                "single-token streams and one-token window remainders."
            ),
            "packed_tokens": (
                "Paragraph token count plus separator_tokens_inserted when "
                "chapter packing is enabled; otherwise equals total_tokens."
            ),
            "windows_generated": (
                "Number of stored causal windows; each supplies context_length "
                "inputs and context_length shifted targets after batching."
            ),
            "sequence_token_length": (
                "Stored window length per sequence, at most context_length + 1."
            ),
        },
    }
    return statistics


def format_dataset_summary(dataset: PreparedDataset) -> List[str]:
    """Return a readable, text-free dataset summary."""
    statistics = dataset.statistics
    manifest = dataset.manifest or {}
    lines: List[str] = []
    format_version = manifest.get("format_version", DATASET_FORMAT_VERSION)
    lines.append("Format: {} v{}".format(DATASET_FORMAT_NAME, format_version))
    if dataset.root is not None:
        lines.append("Dataset: {}".format(dataset.root))
    if manifest.get("dataset_id"):
        lines.append("Dataset ID: {}".format(manifest["dataset_id"]))
    tokenizer = dataset.tokenizer
    lines.append(
        "Tokenizer: {} (BPE, vocab {}, merges {}, sha256 {})".format(
            tokenizer.identifier,
            tokenizer.vocab_size,
            tokenizer.learned_merges,
            tokenizer.sha256,
        )
    )
    lines.append(
        "Split: {} (seed {}, validation fraction {})".format(
            dataset.config.split_strategy,
            dataset.config.seed,
            dataset.config.validation_fraction,
        )
    )
    lines.append(
        "Sequence: context length {}, window {} tokens, {} windows".format(
            dataset.config.context_length,
            dataset.config.window_tokens,
            dataset.config.window_strategy,
        )
    )
    lines.append(
        "Books: {}; chapters: {}; paragraphs: {} ({} empty)".format(
            statistics.get("books_processed"),
            statistics.get("chapters_processed"),
            statistics.get("paragraphs_processed"),
            statistics.get("empty_paragraphs"),
        )
    )
    lines.append(
        "Tokens: total {}; train {}; validation {}; dropped {}".format(
            statistics.get("total_tokens"),
            statistics.get("train_tokens"),
            statistics.get("validation_tokens"),
            statistics.get("dropped_tokens"),
        )
    )
    lines.append(
        "Sequences: train {}; validation {}; total {}".format(
            statistics.get("train_sequences"),
            statistics.get("validation_sequences"),
            statistics.get("total_sequences"),
        )
    )
    token_lengths = statistics.get("paragraph_token_length", {})
    if token_lengths.get("count"):
        lines.append(
            "Paragraph tokens: min {}, median {}, mean {}, max {}; "
            "shorter than context {}; shorter than window {}".format(
                token_lengths.get("minimum"),
                token_lengths.get("median"),
                token_lengths.get("mean"),
                token_lengths.get("maximum"),
                statistics.get("paragraphs_shorter_than_context_length"),
                statistics.get("paragraphs_shorter_than_window"),
            )
        )
    sequence_lengths = statistics.get("sequence_token_length", {})
    if sequence_lengths.get("count"):
        lines.append(
            "Sequence tokens: min {}, median {}, mean {}, max {}".format(
                sequence_lengths.get("minimum"),
                sequence_lengths.get("median"),
                sequence_lengths.get("mean"),
                sequence_lengths.get("maximum"),
            )
        )
    assignments = statistics.get("split_assignments", {})
    for name in ("train", "validation"):
        entry = assignments.get(name, {})
        lines.append(
            "{} books: {}; chapters: {}; windows: {}".format(
                name.capitalize(),
                ", ".join(entry.get("book_ids", [])) or "none",
                entry.get("chapter_count", 0),
                entry.get("sequence_count", 0),
            )
        )
    return lines


def _check(
    checks: List[Dict[str, str]],
    errors: List[str],
    warnings: List[str],
    name: str,
    ok: bool,
    message: str,
    *,
    severity: str = "error",
) -> None:
    status = "ok" if ok else severity
    checks.append({"name": name, "status": status, "message": message})
    if ok:
        return
    if severity == "warning":
        warnings.append(message)
    else:
        errors.append(message)


def validate_prepared_dataset(
    dataset: PreparedDataset,
    *,
    corpus_dir: Optional[Union[str, Path]] = None,
    tokenizer_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Validate artifact consistency, provenance, leakage, and source hashes."""
    checks: List[Dict[str, str]] = []
    errors: List[str] = []
    warnings: List[str] = []

    _check(
        checks,
        errors,
        warnings,
        "manifest_format",
        (dataset.manifest or {}).get("format") == DATASET_FORMAT_NAME,
        "Dataset manifest uses the expected format.",
    )
    _check(
        checks,
        errors,
        warnings,
        "both_splits_nonempty",
        bool(dataset.train.sequences) and bool(dataset.validation.sequences),
        "Both training and validation splits contain sequences.",
    )
    chapter_overlap = dataset.train.chapter_keys.intersection(
        dataset.validation.chapter_keys
    )
    _check(
        checks,
        errors,
        warnings,
        "chapter_leakage",
        not chapter_overlap,
        (
            "No chapter appears in both splits."
            if not chapter_overlap
            else "Chapters appear in both splits: {}.".format(
                sorted(chapter_overlap)[:5]
            )
        ),
    )
    if dataset.config.split_strategy == "book":
        book_overlap = dataset.train.book_ids.intersection(
            dataset.validation.book_ids
        )
        _check(
            checks,
            errors,
            warnings,
            "book_leakage",
            not book_overlap,
            (
                "No book appears in both splits."
                if not book_overlap
                else "Books appear in both splits: {}.".format(sorted(book_overlap))
            ),
        )

    token_errors: List[str] = []
    seen_windows = set()
    from novellm.dataset.dataset import _allowed_stored_special_token_ids

    preparation = (
        dataset.manifest.get("sequence_preparation")
        if isinstance(dataset.manifest, Mapping)
        else None
    )
    allowed_stored_special_ids = _allowed_stored_special_token_ids(
        dataset.config.packing_scope,
        dataset.tokenizer,
        preparation if isinstance(preparation, Mapping) else None,
    )
    for split in (dataset.train, dataset.validation):
        for sequence in split.sequences:
            if not 2 <= sequence.token_count <= dataset.config.window_tokens:
                token_errors.append(
                    "{} sequence {} has invalid length.".format(
                        split.name, sequence.sequence_id
                    )
                )
            if any(
                token_id < 0 or token_id >= dataset.tokenizer.vocab_size
                for token_id in sequence.tokens
            ):
                token_errors.append(
                    "{} sequence {} contains an out-of-range token ID.".format(
                        split.name, sequence.sequence_id
                    )
                )
            if any(
                token_id in dataset.tokenizer.special_token_ids
                and token_id not in allowed_stored_special_ids
                for token_id in sequence.tokens
            ):
                token_errors.append(
                    "{} sequence {} contains an invalid or special token ID.".format(
                        split.name, sequence.sequence_id
                    )
                )
            if dataset.config.packing_scope == "chapter":
                window_key = (
                    split.name,
                    sequence.book_id,
                    sequence.chapter_index,
                    sequence.window_index,
                )
            else:
                window_key = (
                    split.name,
                    sequence.book_id,
                    sequence.chapter_index,
                    sequence.paragraph_index,
                    sequence.window_index,
                )
            if window_key in seen_windows:
                token_errors.append(
                    "Duplicate window provenance: {}.".format(window_key)
                )
            seen_windows.add(window_key)
    _check(
        checks,
        errors,
        warnings,
        "token_integrity",
        not token_errors,
        (
            "All sequence token IDs are valid and text tokens exclude reserved IDs."
            if not token_errors
            else "; ".join(token_errors[:5])
        ),
    )

    statistics = dataset.statistics
    count_errors = []
    if statistics.get("train_tokens") != dataset.train.token_count:
        count_errors.append("train token count")
    if statistics.get("validation_tokens") != dataset.validation.token_count:
        count_errors.append("validation token count")
    if statistics.get("train_sequences") != dataset.train.sequence_count:
        count_errors.append("train sequence count")
    if statistics.get("validation_sequences") != dataset.validation.sequence_count:
        count_errors.append("validation sequence count")
    assigned_tokens = dataset.train.token_count + dataset.validation.token_count
    dropped_tokens = int(statistics.get("dropped_tokens", -1))
    if dataset.config.packing_scope == "chapter":
        packed_tokens = int(statistics.get("packed_tokens", -1))
        if packed_tokens != assigned_tokens + dropped_tokens:
            count_errors.append("packed token accounting")
    else:
        total_tokens = int(statistics.get("total_tokens", -1))
        if total_tokens != assigned_tokens + dropped_tokens:
            count_errors.append("total token accounting")
    _check(
        checks,
        errors,
        warnings,
        "statistics_consistency",
        not count_errors,
        (
            "Manifest statistics match artifact sequence and token counts."
            if not count_errors
            else "Manifest statistics disagree with artifacts: {}.".format(
                ", ".join(count_errors)
            )
        ),
    )

    selected_tokenizer = (
        Path(tokenizer_path).expanduser()
        if tokenizer_path is not None
        else Path(dataset.tokenizer.path).expanduser()
    )
    if selected_tokenizer.is_file():
        actual_hash = sha256_file(selected_tokenizer)
        _check(
            checks,
            errors,
            warnings,
            "tokenizer_hash",
            actual_hash == dataset.tokenizer.sha256,
            (
                "Tokenizer file hash matches the dataset manifest."
                if actual_hash == dataset.tokenizer.sha256
                else "Tokenizer hash mismatch: {} vs {}.".format(
                    actual_hash, dataset.tokenizer.sha256
                )
            ),
        )
    else:
        _check(
            checks,
            errors,
            warnings,
            "tokenizer_hash",
            False,
            "Tokenizer file is missing: {}.".format(selected_tokenizer),
        )

    if corpus_dir is not None:
        from novellm.dataset.preparation import load_literary_corpus

        try:
            corpus = load_literary_corpus(corpus_dir)
        except DatasetError as exc:
            _check(
                checks,
                errors,
                warnings,
                "corpus_source",
                False,
                "Corpus could not be reloaded for source verification: {}.".format(
                    exc
                ),
            )
            corpus = None
        if corpus is not None:
            source_hashes = corpus.source_hashes()
            processed_hashes = corpus.processed_hashes()
            source_ok = source_hashes == statistics.get("source_hashes")
            processed_ok = processed_hashes == statistics.get(
                "processed_file_hashes"
            )
            _check(
                checks,
                errors,
                warnings,
                "source_hashes",
                source_ok,
                (
                    "Source SHA-256 hashes match the dataset provenance."
                    if source_ok
                    else "Corpus source hashes differ from the dataset manifest."
                ),
            )
            _check(
                checks,
                errors,
                warnings,
                "processed_file_hashes",
                processed_ok,
                (
                    "Processed-book hashes match the dataset provenance."
                    if processed_ok
                    else "Processed-book hashes differ from the dataset manifest."
                ),
            )
            counts_ok = (
                corpus.book_count == statistics.get("books_processed")
                and corpus.chapter_count == statistics.get("chapters_processed")
                and corpus.paragraph_count
                == statistics.get("paragraphs_processed")
            )
            _check(
                checks,
                errors,
                warnings,
                "corpus_counts",
                counts_ok,
                (
                    "Corpus book, chapter, and paragraph counts match."
                    if counts_ok
                    else "Corpus counts differ from the dataset statistics."
                ),
            )

    status = "ok"
    if errors:
        status = "error"
    elif warnings:
        status = "warning"
    return {
        "status": status,
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
        "check_count": len(checks),
    }
