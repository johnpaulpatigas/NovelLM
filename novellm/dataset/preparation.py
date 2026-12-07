"""Literary corpus loading, BPE verification, and token-dataset construction."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from novellm.corpus.io import (
    CorpusError,
    corpus_paths,
    read_json,
    sha256_file,
)
from novellm.dataset.dataset import (
    DatasetConfig,
    DatasetError,
    DatasetSplit,
    LiteraryCorpus,
    CorpusBook,
    CorpusChapter,
    CorpusParagraph,
    PreparedDataset,
    TokenSequence,
    TokenizerReference,
)
from novellm.dataset.splitting import (
    chapter_keys_for_books,
    split_book_ids,
    split_chapter_keys,
)
from novellm.tokenizer import (
    BASE_BYTE_COUNT,
    BPETokenizer,
    TokenizerFormatError,
    load_tokenizer,
)
from novellm.tokenizer.special_tokens import (
    BOS_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    SEP_TOKEN,
)

EXPECTED_BPE_2048_VOCAB_SIZE = 2048
EXPECTED_SPECIAL_TOKENS = {
    PAD_TOKEN: 256,
    BOS_TOKEN: 257,
    EOS_TOKEN: 258,
    SEP_TOKEN: 259,
}
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class ParagraphWindowPlan:
    """Disjoint causal windows derived from one paragraph's token IDs."""

    windows: Tuple[Tuple[int, ...], ...]
    dropped_tail_tokens: int = 0
    single_token_excluded: bool = False
    empty: bool = False

    @property
    def dropped_tokens(self) -> int:
        return self.dropped_tail_tokens + (1 if self.single_token_excluded else 0)


def load_verified_tokenizer(
    path: Union[str, Path],
    *,
    expected_vocab_size: int | None = None,
) -> TokenizerReference:
    """Load the selected BPE artifact and verify all M3.1 requirements.

    The tokenizer is never reconstructed from hardcoded merges.  It is loaded
    through the existing serialization interface, which validates the
    serialized integrity digest, format version, merge table, and vocabulary.
    """
    source = Path(path).expanduser()
    if not source.is_file():
        raise DatasetError(
            "Tokenizer artifact does not exist: {}. Expected a valid BPE JSON "
            "artifact.".format(source)
        )
    if expected_vocab_size is not None and (
        not isinstance(expected_vocab_size, int)
        or isinstance(expected_vocab_size, bool)
        or expected_vocab_size < BASE_BYTE_COUNT
    ):
        raise ValueError("expected_vocab_size must be None or an integer >= 256.")
    try:
        payload = read_json(source)
    except CorpusError as exc:
        raise DatasetError(
            "Tokenizer artifact is not readable JSON ({}): {}.".format(source, exc)
        ) from exc
    try:
        tokenizer = load_tokenizer(source)
    except TokenizerFormatError as exc:
        raise DatasetError(
            "Tokenizer artifact failed serialization validation ({}): {}.".format(
                source, exc
            )
        ) from exc
    if not isinstance(tokenizer, BPETokenizer):
        raise DatasetError(
            "Expected a BPE tokenizer at {}; found {!r}.".format(
                source,
                getattr(tokenizer, "tokenizer_type", type(tokenizer).__name__),
            )
        )
    if (
        expected_vocab_size is not None
        and tokenizer.vocab_size != expected_vocab_size
    ):
        raise DatasetError(
            "Tokenizer vocabulary size is {}; expected exactly {}.".format(
                tokenizer.vocab_size, expected_vocab_size
            )
        )
    actual_specials = {
        special.token: special.id for special in tokenizer.special_tokens.tokens
    }
    if actual_specials != EXPECTED_SPECIAL_TOKENS:
        raise DatasetError(
            "Tokenizer special-token definitions do not match the required "
            "PAD/BOS/EOS/SEP IDs 256-259: {}.".format(actual_specials)
        )
    if not isinstance(payload, Mapping):
        raise DatasetError("Tokenizer payload must be a JSON object.")
    training_config = tokenizer.training_config or {}
    algorithm_version = training_config.get("algorithm_version")
    if not isinstance(algorithm_version, str) or not algorithm_version:
        raise DatasetError(
            "Tokenizer does not record a BPE algorithm version in training_config."
        )
    integrity = payload.get("integrity")
    if not isinstance(integrity, Mapping):
        raise DatasetError("Tokenizer payload is missing an integrity object.")
    return TokenizerReference(
        path=str(source.resolve()),
        identifier=source.stem,
        sha256=sha256_file(source),
        integrity_digest=str(integrity.get("digest")),
        format=str(payload.get("format")),
        format_version=int(payload.get("format_version")),
        algorithm_version=algorithm_version,
        vocab_size=tokenizer.vocab_size,
        base_vocabulary_size=tokenizer.base_vocabulary_size,
        special_tokens=tuple(
            (special.token, special.id) for special in tokenizer.special_tokens.tokens
        ),
        learned_merges=len(tokenizer.merges),
    )


def _book_title(payload: Mapping[str, Any]) -> str:
    metadata = payload.get("metadata")
    if isinstance(metadata, Mapping):
        title = metadata.get("title")
        if isinstance(title, str) and title.strip():
            return title
    book_id = payload.get("book_id")
    if isinstance(book_id, str) and book_id:
        return book_id
    raise DatasetError("Processed book has no usable title or book_id.")


def _chapter_title(chapter: Mapping[str, Any]) -> Optional[str]:
    title = chapter.get("title")
    if isinstance(title, str) and title.strip():
        return title
    headings = chapter.get("headings")
    if isinstance(headings, list):
        for heading in headings:
            if isinstance(heading, str) and heading.strip():
                return heading
    return None


def _source_hash(payload: Mapping[str, Any], location: str) -> str:
    source = payload.get("source")
    if not isinstance(source, Mapping):
        raise DatasetError(
            "Processed book {} is missing its source metadata.".format(location)
        )
    value = source.get("sha256")
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise DatasetError(
            "Processed book {} has an invalid source SHA-256 value.".format(location)
        )
    return value


def load_literary_corpus(corpus_dir: Union[str, Path]) -> LiteraryCorpus:
    """Load processed books while preserving book/chapter/paragraph identity."""
    paths = corpus_paths(corpus_dir)
    processed_dir = paths["processed"]
    if not processed_dir.is_dir():
        raise DatasetError(
            "Processed corpus directory does not exist: {}. Run corpus extract "
            "first.".format(processed_dir)
        )
    processed_files = sorted(processed_dir.glob("*.json"))
    if not processed_files:
        raise DatasetError(
            "No processed books found in {}. Run corpus extract first.".format(
                processed_dir
            )
        )

    manifest_path = paths["metadata"] / "books.json"
    manifest_sha256: Optional[str] = None
    manifest_path_value: Optional[str] = None
    if manifest_path.is_file():
        try:
            manifest = read_json(manifest_path)
        except CorpusError as exc:
            raise DatasetError(
                "Corpus manifest is unreadable ({}): {}.".format(manifest_path, exc)
            ) from exc
        if not isinstance(manifest, Mapping):
            raise DatasetError("Corpus manifest must be a JSON object.")
        manifest_sha256 = sha256_file(manifest_path)
        manifest_path_value = str(manifest_path.resolve())

    books: List[CorpusBook] = []
    seen_book_ids = set()
    seen_chapter_ids = set()
    excluded_role_counts: Dict[str, int] = {"structural": 0, "supplementary": 0, "unknown": 0}
    for path in processed_files:
        try:
            payload = read_json(path)
        except CorpusError as exc:
            raise DatasetError(
                "Processed book is unreadable ({}): {}.".format(path, exc)
            ) from exc
        if not isinstance(payload, Mapping):
            raise DatasetError("Processed book must be a JSON object: {}.".format(path))
        if payload.get("schema_version") != 1:
            raise DatasetError(
                "Processed book {} has unsupported schema version {!r}.".format(
                    path, payload.get("schema_version")
                )
            )
        book_id = payload.get("book_id")
        if not isinstance(book_id, str) or not book_id:
            raise DatasetError("Processed book {} has no valid book_id.".format(path))
        if book_id in seen_book_ids:
            raise DatasetError("Duplicate processed book_id {!r}.".format(book_id))
        seen_book_ids.add(book_id)
        title = _book_title(payload)
        source_sha256 = _source_hash(payload, str(path))
        raw_chapters = payload.get("chapters")
        if not isinstance(raw_chapters, list):
            raise DatasetError(
                "Processed book {} has no chapters array.".format(path)
            )

        chapters: List[CorpusChapter] = []
        for chapter_index, raw_chapter in enumerate(raw_chapters):
            location = "{} chapter {}".format(path.name, chapter_index)
            if not isinstance(raw_chapter, Mapping):
                raise DatasetError("{} is not a JSON object.".format(location))
            content_role = raw_chapter.get("content_role", "narrative")
            if content_role != "narrative":
                role_key = str(content_role)
                excluded_role_counts[role_key] = excluded_role_counts.get(role_key, 0) + 1
                continue
            chapter_id = raw_chapter.get("chapter_id")
            if chapter_id is not None and not isinstance(chapter_id, str):
                raise DatasetError("{} has a non-string chapter_id.".format(location))
            if chapter_id is not None:
                chapter_key = (book_id, chapter_id)
                if chapter_key in seen_chapter_ids:
                    raise DatasetError(
                        "Duplicate chapter_id {!r} in book {}.".format(
                            chapter_id, book_id
                        )
                    )
                seen_chapter_ids.add(chapter_key)
            raw_paragraphs = raw_chapter.get("paragraphs")
            if not isinstance(raw_paragraphs, list):
                raise DatasetError(
                    "{} has no paragraphs array.".format(location)
                )
            paragraphs: List[CorpusParagraph] = []
            for paragraph_index, raw_paragraph in enumerate(raw_paragraphs):
                paragraph_location = "{} paragraph {}".format(
                    location, paragraph_index
                )
                if not isinstance(raw_paragraph, Mapping):
                    raise DatasetError(
                        "{} is not a JSON object.".format(paragraph_location)
                    )
                text = raw_paragraph.get("text")
                if not isinstance(text, str):
                    raise DatasetError(
                        "{} has missing or non-string text.".format(
                            paragraph_location
                        )
                    )
                paragraph_id = raw_paragraph.get("paragraph_id")
                if paragraph_id is None:
                    paragraph_id = "p-{:04d}".format(paragraph_index + 1)
                elif not isinstance(paragraph_id, str) or not paragraph_id:
                    raise DatasetError(
                        "{} has an invalid paragraph_id.".format(paragraph_location)
                    )
                kind = raw_paragraph.get("kind", "paragraph")
                if not isinstance(kind, str) or not kind:
                    raise DatasetError(
                        "{} has an invalid kind.".format(paragraph_location)
                    )
                raw_text = raw_paragraph.get("raw_text")
                raw_text_length = len(raw_text) if isinstance(raw_text, str) else None
                paragraphs.append(
                    CorpusParagraph(
                        paragraph_index=paragraph_index,
                        paragraph_id=paragraph_id,
                        kind=kind,
                        text=text,
                        raw_text_length=raw_text_length,
                    )
                )
            chapters.append(
                CorpusChapter(
                    book_id=book_id,
                    book_title=title,
                    chapter_index=chapter_index,
                    chapter_id=chapter_id,
                    title=_chapter_title(raw_chapter),
                    paragraphs=tuple(paragraphs),
                )
            )
        books.append(
            CorpusBook(
                book_id=book_id,
                title=title,
                source_sha256=source_sha256,
                processed_path=str(path.resolve()),
                processed_sha256=sha256_file(path),
                chapters=tuple(chapters),
            )
        )

    books.sort(key=lambda book: book.book_id)
    return LiteraryCorpus(
        books=tuple(books),
        corpus_root=str(paths["root"].resolve()),
        manifest_path=manifest_path_value,
        manifest_sha256=manifest_sha256,
        excluded_role_counts=excluded_role_counts,
    )


def _validate_encoded_ids(
    token_ids: Sequence[int],
    tokenizer: TokenizerReference,
    location: str,
) -> None:
    special_ids = tokenizer.special_token_ids
    for token_id in token_ids:
        if not isinstance(token_id, int) or isinstance(token_id, bool):
            raise DatasetError(
                "{} produced a non-integer token ID.".format(location)
            )
        if token_id < 0 or token_id >= tokenizer.vocab_size:
            raise DatasetError(
                "{} produced token ID {} outside vocabulary 0-{}.".format(
                    location, token_id, tokenizer.vocab_size - 1
                )
            )
        if token_id in special_ids:
            raise DatasetError(
                "{} produced reserved special-token ID {} from ordinary text.".format(
                    location, token_id
                )
            )


def encode_corpus(
    corpus: LiteraryCorpus,
    tokenizer: TokenizerReference,
    *,
    loaded_tokenizer: Optional[BPETokenizer] = None,
) -> LiteraryCorpus:
    """Encode every paragraph independently and verify exact round trips."""
    tokenizer_impl = loaded_tokenizer
    if tokenizer_impl is None:
        try:
            tokenizer_impl = load_tokenizer(tokenizer.path)
        except TokenizerFormatError as exc:
            raise DatasetError(
                "Tokenizer could not be reloaded for encoding: {}.".format(exc)
            ) from exc
    if not isinstance(tokenizer_impl, BPETokenizer):
        raise DatasetError("Encoding requires the selected BPE tokenizer.")

    encoded_books: List[CorpusBook] = []
    for book in corpus.books:
        encoded_chapters: List[CorpusChapter] = []
        for chapter in book.chapters:
            encoded_paragraphs: List[CorpusParagraph] = []
            for paragraph in chapter.paragraphs:
                location = "{} chapter {} paragraph {}".format(
                    book.book_id, chapter.chapter_index, paragraph.paragraph_index
                )
                if paragraph.text == "":
                    token_ids: Tuple[int, ...] = ()
                else:
                    try:
                        encoded = tokenizer_impl.encode(paragraph.text)
                    except Exception as exc:  # TokenizerError is a ValueError
                        raise DatasetError(
                            "Tokenization failed for {}: {}.".format(location, exc)
                        ) from exc
                    _validate_encoded_ids(encoded, tokenizer, location)
                    try:
                        decoded = tokenizer_impl.decode(encoded)
                    except Exception as exc:
                        raise DatasetError(
                            "Decoding failed during round-trip verification for "
                            "{}: {}.".format(location, exc)
                        ) from exc
                    if decoded != paragraph.text:
                        raise DatasetError(
                            "Exact text-to-token round trip failed for {}.".format(
                                location
                            )
                        )
                    token_ids = tuple(int(token_id) for token_id in encoded)
                    if not token_ids:
                        raise DatasetError(
                            "{} is non-empty but encoded to zero tokens.".format(
                                location
                            )
                        )
                encoded_paragraphs.append(
                    replace(paragraph, token_ids=token_ids)
                )
            encoded_chapters.append(
                replace(chapter, paragraphs=tuple(encoded_paragraphs))
            )
        encoded_books.append(replace(book, chapters=tuple(encoded_chapters)))
    return replace(corpus, books=tuple(encoded_books))


def window_paragraph_tokens(
    token_ids: Sequence[int], context_length: int
) -> ParagraphWindowPlan:
    """Split one paragraph into disjoint causal windows.

    A full window stores ``context_length + 1`` tokens so that its first
    ``context_length`` tokens are inputs and the next ``context_length`` tokens
    are shifted targets.  Paragraphs shorter than a full window are retained as
    one short window and padded only at batch collation time.

    A final remainder of exactly one token cannot form an input/target pair, so
    it is excluded and reported as a dropped token.
    """
    if (
        not isinstance(context_length, int)
        or isinstance(context_length, bool)
        or context_length < 1
    ):
        raise ValueError("context_length must be a positive integer.")
    values = tuple(int(token_id) for token_id in token_ids)
    window_tokens = context_length + 1
    if not values:
        return ParagraphWindowPlan(windows=(), empty=True)
    if len(values) == 1:
        return ParagraphWindowPlan(
            windows=(), single_token_excluded=True
        )
    if len(values) <= window_tokens:
        return ParagraphWindowPlan(windows=(values,))
    full_windows, remainder = divmod(len(values), window_tokens)
    windows: List[Tuple[int, ...]] = []
    for index in range(full_windows):
        start = index * window_tokens
        windows.append(values[start : start + window_tokens])
    dropped_tail = 0
    if remainder >= 2:
        windows.append(values[full_windows * window_tokens :])
    elif remainder == 1:
        dropped_tail = 1
    return ParagraphWindowPlan(
        windows=tuple(windows), dropped_tail_tokens=dropped_tail
    )


def pack_chapter_paragraph_tokens(
    paragraphs: Sequence[CorpusParagraph],
    sep_token_id: int,
) -> Tuple[Tuple[int, ...], List[Tuple[int, int, int]], int]:
    """Concatenate non-empty paragraph token IDs with SEP between paragraphs.

    Returns the packed stream, paragraph boundaries as
    ``(paragraph_index, start, end)`` half-open spans in the stream, and the
    number of separator tokens inserted.
    """
    if (
        not isinstance(sep_token_id, int)
        or isinstance(sep_token_id, bool)
        or sep_token_id < 0
    ):
        raise ValueError("sep_token_id must be a non-negative integer.")
    stream: List[int] = []
    boundaries: List[Tuple[int, int, int]] = []
    separator_count = 0
    for paragraph in paragraphs:
        if paragraph.is_empty:
            continue
        if paragraph.token_ids is None:
            raise DatasetError("Chapter paragraph was not encoded.")
        tokens = paragraph.token_ids
        if boundaries and stream:
            stream.append(sep_token_id)
            separator_count += 1
        start = len(stream)
        stream.extend(tokens)
        boundaries.append((paragraph.paragraph_index, start, len(stream)))
    return tuple(stream), boundaries, separator_count


def _paragraph_span_for_window(
    boundaries: Sequence[Tuple[int, int, int]],
    window_start: int,
    window_end: int,
) -> Tuple[int, int]:
    first: Optional[int] = None
    last: Optional[int] = None
    for paragraph_index, boundary_start, boundary_end in boundaries:
        if boundary_end <= window_start or boundary_start >= window_end:
            continue
        if first is None:
            first = paragraph_index
        last = paragraph_index
    if first is None or last is None:
        raise DatasetError("Window does not overlap any packed paragraph span.")
    return first, last


def _paragraph_for_index(
    chapter: CorpusChapter, paragraph_index: int
) -> CorpusParagraph:
    for paragraph in chapter.paragraphs:
        if paragraph.paragraph_index == paragraph_index:
            return paragraph
    raise DatasetError(
        "Chapter {}/{} has no paragraph index {}.".format(
            chapter.book_id, chapter.chapter_index, paragraph_index
        )
    )


def _append_window_sequences(
    sequences: List[TokenSequence],
    *,
    chapter: CorpusChapter,
    stream: Sequence[int],
    boundaries: Sequence[Tuple[int, int, int]],
    plan: ParagraphWindowPlan,
    tokenizer: TokenizerReference,
    packing_scope: str,
) -> None:
    stream_offset = 0
    for window_index, window in enumerate(plan.windows):
        window_start = stream_offset
        window_end = window_start + len(window)
        stream_offset = window_end
        start_index, end_index = _paragraph_span_for_window(
            boundaries, window_start, window_end
        )
        lead = _paragraph_for_index(chapter, start_index)
        window_count = len(plan.windows)
        sequences.append(
            TokenSequence(
                sequence_id=len(sequences),
                tokens=window,
                book_id=chapter.book_id,
                book_title=chapter.book_title,
                chapter_index=chapter.chapter_index,
                chapter_id=chapter.chapter_id,
                chapter_title=chapter.title,
                paragraph_index=start_index,
                paragraph_id=lead.paragraph_id,
                kind=lead.kind,
                original_text_length=lead.text_length,
                raw_text_length=lead.raw_text_length,
                paragraph_token_count=len(stream),
                window_index=window_index,
                window_count=window_count,
                tokenizer_id=tokenizer.identifier,
                tokenizer_version=tokenizer.version,
                packing_scope=packing_scope,
                paragraph_start_index=start_index,
                paragraph_end_index=end_index,
            )
        )


def _build_split_sequences(
    chapters: Sequence[CorpusChapter],
    context_length: int,
    tokenizer: TokenizerReference,
    split_name: str,
    *,
    packing_scope: str = "paragraph",
    sep_token_id: int,
) -> Tuple[DatasetSplit, Dict[str, int]]:
    sequences: List[TokenSequence] = []
    counters = {
        "empty_paragraphs": 0,
        "single_token_paragraphs": 0,
        "dropped_single_token_tokens": 0,
        "paragraphs_with_dropped_tail": 0,
        "dropped_tail_tokens": 0,
        "separator_tokens_inserted": 0,
        "single_token_chapters": 0,
        "chapters_with_dropped_tail": 0,
    }
    for chapter in sorted(chapters, key=lambda item: item.key):
        if packing_scope == "chapter":
            for paragraph in chapter.paragraphs:
                if paragraph.is_empty:
                    counters["empty_paragraphs"] += 1
            stream, boundaries, separator_count = pack_chapter_paragraph_tokens(
                chapter.paragraphs, sep_token_id
            )
            if not stream:
                continue
            counters["separator_tokens_inserted"] += separator_count
            plan = window_paragraph_tokens(stream, context_length)
            if plan.single_token_excluded:
                counters["single_token_chapters"] += 1
                counters["dropped_single_token_tokens"] += 1
                continue
            if plan.dropped_tail_tokens:
                counters["chapters_with_dropped_tail"] += 1
                counters["dropped_tail_tokens"] += plan.dropped_tail_tokens
            _append_window_sequences(
                sequences,
                chapter=chapter,
                stream=stream,
                boundaries=boundaries,
                plan=plan,
                tokenizer=tokenizer,
                packing_scope="chapter",
            )
            continue

        for paragraph in chapter.paragraphs:
            if paragraph.is_empty:
                counters["empty_paragraphs"] += 1
                continue
            if paragraph.token_ids is None:
                raise DatasetError(
                    "Corpus paragraph {}/{}/{} was not encoded.".format(
                        chapter.book_id,
                        chapter.chapter_index,
                        paragraph.paragraph_index,
                    )
                )
            tokens = paragraph.token_ids
            plan = window_paragraph_tokens(tokens, context_length)
            if plan.empty:
                counters["empty_paragraphs"] += 1
                continue
            if plan.single_token_excluded:
                counters["single_token_paragraphs"] += 1
                counters["dropped_single_token_tokens"] += 1
                continue
            if plan.dropped_tail_tokens:
                counters["paragraphs_with_dropped_tail"] += 1
                counters["dropped_tail_tokens"] += plan.dropped_tail_tokens
            window_count = len(plan.windows)
            for window_index, window in enumerate(plan.windows):
                sequences.append(
                    TokenSequence(
                        sequence_id=len(sequences),
                        tokens=window,
                        book_id=chapter.book_id,
                        book_title=chapter.book_title,
                        chapter_index=chapter.chapter_index,
                        chapter_id=chapter.chapter_id,
                        chapter_title=chapter.title,
                        paragraph_index=paragraph.paragraph_index,
                        paragraph_id=paragraph.paragraph_id,
                        kind=paragraph.kind,
                        original_text_length=paragraph.text_length,
                        raw_text_length=paragraph.raw_text_length,
                        paragraph_token_count=len(tokens),
                        window_index=window_index,
                        window_count=window_count,
                        tokenizer_id=tokenizer.identifier,
                        tokenizer_version=tokenizer.version,
                        packing_scope="paragraph",
                        paragraph_start_index=paragraph.paragraph_index,
                        paragraph_end_index=paragraph.paragraph_index,
                    )
                )
    if not sequences:
        raise DatasetError(
            "{} split produced no trainable sequences; add longer paragraphs or "
            "reduce the context length.".format(split_name)
        )
    return DatasetSplit(name=split_name, sequences=tuple(sequences)), counters


def _corpus_summary(corpus: LiteraryCorpus) -> Dict[str, Any]:
    books: List[Dict[str, Any]] = []
    for book in corpus.books:
        books.append(
            {
                "book_id": book.book_id,
                "title": book.title,
                "source_sha256": book.source_sha256,
                "processed_path": book.processed_path,
                "processed_sha256": book.processed_sha256,
                "chapter_count": book.chapter_count,
                "paragraph_count": book.paragraph_count,
                "chapters": [
                    {
                        "chapter_index": chapter.chapter_index,
                        "chapter_id": chapter.chapter_id,
                        "title": chapter.title,
                        "paragraph_count": len(chapter.paragraphs),
                    }
                    for chapter in book.chapters
                ],
            }
        )
    return {
        "root": corpus.corpus_root,
        "manifest_path": corpus.manifest_path,
        "manifest_sha256": corpus.manifest_sha256,
        "book_count": corpus.book_count,
        "chapter_count": corpus.chapter_count,
        "paragraph_count": corpus.paragraph_count,
        "excluded_role_counts": dict(corpus.excluded_role_counts),
        "source_hashes": corpus.source_hashes(),
        "processed_file_hashes": corpus.processed_hashes(),
        "books": books,
    }


def prepare_dataset(
    corpus_dir: Union[str, Path],
    tokenizer_path: Union[str, Path],
    *,
    split_strategy: str = "chapter",
    validation_fraction: float = 0.1,
    seed: int = 17,
    context_length: int = 128,
    packing_scope: str = "paragraph",
    expected_vocab_size: int | None = None,
) -> PreparedDataset:
    """Load, tokenize, split, and describe a deterministic token dataset."""
    config = DatasetConfig(
        context_length=context_length,
        split_strategy=split_strategy,
        validation_fraction=validation_fraction,
        seed=seed,
        packing_scope=packing_scope,
    )
    tokenizer = load_verified_tokenizer(
        tokenizer_path, expected_vocab_size=expected_vocab_size
    )
    corpus = load_literary_corpus(corpus_dir)
    encoded = encode_corpus(corpus, tokenizer)

    if config.split_strategy == "book":
        train_books, validation_books = split_book_ids(
            [book.book_id for book in encoded.books],
            validation_fraction=config.validation_fraction,
            seed=config.seed,
        )
        validation_book_set = set(validation_books)
        train_chapters = tuple(
            chapter
            for book in encoded.books
            if book.book_id not in validation_book_set
            for chapter in book.chapters
        )
        validation_chapters = tuple(
            chapter
            for book in encoded.books
            if book.book_id in validation_book_set
            for chapter in book.chapters
        )
    else:
        train_keys, validation_keys = split_chapter_keys(
            chapter_keys_for_books(encoded.books),
            validation_fraction=config.validation_fraction,
            seed=config.seed,
        )
        train_key_set = set(train_keys)
        validation_key_set = set(validation_keys)
        train_chapters = tuple(
            chapter
            for chapter in encoded.chapters()
            if chapter.key in train_key_set
        )
        validation_chapters = tuple(
            chapter
            for chapter in encoded.chapters()
            if chapter.key in validation_key_set
        )

    sep_token_id = tokenizer.special_token_id(SEP_TOKEN)
    train_split, train_counts = _build_split_sequences(
        train_chapters,
        config.context_length,
        tokenizer,
        "train",
        packing_scope=config.packing_scope,
        sep_token_id=sep_token_id,
    )
    validation_split, validation_counts = _build_split_sequences(
        validation_chapters,
        config.context_length,
        tokenizer,
        "validation",
        packing_scope=config.packing_scope,
        sep_token_id=sep_token_id,
    )
    dropped = {
        key: train_counts[key] + validation_counts[key]
        for key in train_counts
    }

    # Imported here so the artifact layer stays free of statistics imports.
    from novellm.dataset.inspection import compute_dataset_statistics

    statistics = compute_dataset_statistics(
        encoded,
        train_split,
        validation_split,
        config,
        tokenizer,
        dropped,
    )
    return PreparedDataset(
        tokenizer=tokenizer,
        config=config,
        train=train_split,
        validation=validation_split,
        corpus=_corpus_summary(encoded),
        statistics=statistics,
    )


def prepare_and_save_dataset(
    corpus_dir: Union[str, Path],
    tokenizer_path: Union[str, Path],
    dataset_dir: Union[str, Path],
    *,
    split_strategy: str = "chapter",
    validation_fraction: float = 0.1,
    seed: int = 17,
    context_length: int = 128,
    packing_scope: str = "paragraph",
    expected_vocab_size: int | None = None,
    overwrite: bool = False,
) -> Tuple[PreparedDataset, Path]:
    """Prepare a dataset, write its artifacts, and reload it for verification."""
    from novellm.dataset.dataset import load_prepared_dataset, save_prepared_dataset

    dataset = prepare_dataset(
        corpus_dir,
        tokenizer_path,
        split_strategy=split_strategy,
        validation_fraction=validation_fraction,
        seed=seed,
        context_length=context_length,
        packing_scope=packing_scope,
        expected_vocab_size=expected_vocab_size,
    )
    manifest_path = save_prepared_dataset(
        dataset, dataset_dir, overwrite=overwrite
    )
    reloaded = load_prepared_dataset(dataset_dir)
    return reloaded, manifest_path
