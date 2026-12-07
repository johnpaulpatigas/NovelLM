"""Tests for deterministic corpus loading, tokenization, and dataset splitting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from novellm.dataset import (
    DatasetError,
    encode_corpus,
    format_dataset_summary,
    load_literary_corpus,
    load_verified_tokenizer,
    prepare_dataset,
    window_paragraph_tokens,
)
from novellm.dataset.preparation import (
    EXPECTED_BPE_2048_VOCAB_SIZE,
    pack_chapter_paragraph_tokens,
)
from novellm.tokenizer.special_tokens import SEP_TOKEN
from novellm.tokenizer import PAD_TOKEN


def _prepared(
    corpus: Path,
    tokenizer: Path,
    *,
    context_length: int = 16,
    seed: int = 17,
    split: str = "chapter",
    packing_scope: str = "paragraph",
):
    return prepare_dataset(
        corpus,
        tokenizer,
        context_length=context_length,
        seed=seed,
        split_strategy=split,
        packing_scope=packing_scope,
    )


def test_prepare_preserves_book_chapter_paragraph_provenance(
    synthetic_corpus: Path, synthetic_tokenizer_path: Path
) -> None:
    dataset = _prepared(synthetic_corpus, synthetic_tokenizer_path)
    corpus = load_literary_corpus(synthetic_corpus)
    tokenizer = load_verified_tokenizer(synthetic_tokenizer_path)
    encoded = encode_corpus(corpus, tokenizer)

    assert dataset.train.sequences
    assert dataset.validation.sequences
    assert dataset.tokenizer.sha256 == tokenizer.sha256
    assert dataset.tokenizer.vocab_size == EXPECTED_BPE_2048_VOCAB_SIZE

    chapters = {
        (chapter.book_id, chapter.chapter_index): chapter
        for chapter in encoded.chapters()
    }
    paragraphs = {
        (chapter.book_id, chapter.chapter_index, paragraph.paragraph_index): paragraph
        for chapter in encoded.chapters()
        for paragraph in chapter.paragraphs
    }
    expected_windows = {
        key: window_paragraph_tokens(paragraph.token_ids or (), 16).windows
        for key, paragraph in paragraphs.items()
        if not paragraph.is_empty
    }

    accounted = {}
    special_ids = tokenizer.special_token_ids
    for split in (dataset.train, dataset.validation):
        for sequence in split.sequences:
            assert 2 <= sequence.token_count <= 17
            assert sequence.book_id in {book.book_id for book in corpus.books}
            chapter = chapters[(sequence.book_id, sequence.chapter_index)]
            paragraph = paragraphs[
                (sequence.book_id, sequence.chapter_index, sequence.paragraph_index)
            ]
            assert sequence.paragraph_id == paragraph.paragraph_id
            assert sequence.original_text_length == len(paragraph.text)
            assert sequence.paragraph_token_count == len(paragraph.token_ids or ())
            assert sequence.chapter_id == chapter.chapter_id
            assert sequence.chapter_title == chapter.title
            assert sequence.tokenizer_id == tokenizer.identifier
            assert not (set(sequence.tokens) & special_ids)
            key = (sequence.book_id, sequence.chapter_index, sequence.paragraph_index)
            accounted.setdefault(key, []).append(sequence)

    for key, windows in expected_windows.items():
        sequences = sorted(accounted.get(key, []), key=lambda item: item.window_index)
        assert len(sequences) == len(windows), key
        assert tuple(sequence.tokens for sequence in sequences) == windows
        assert all(sequence.window_count == len(windows) for sequence in sequences)
        assert [sequence.window_index for sequence in sequences] == list(
            range(len(windows))
        )


def test_preparation_is_deterministic_and_seed_sensitive(
    synthetic_corpus: Path, synthetic_tokenizer_path: Path
) -> None:
    first = _prepared(synthetic_corpus, synthetic_tokenizer_path)
    second = _prepared(synthetic_corpus, synthetic_tokenizer_path)
    for name in ("train", "validation"):
        left = first.split(name)
        right = second.split(name)
        assert left.sequence_count == right.sequence_count
        assert [sequence.tokens for sequence in left.sequences] == [
            sequence.tokens for sequence in right.sequences
        ]
        assert left.chapter_keys == right.chapter_keys

    different_seed = _prepared(
        synthetic_corpus, synthetic_tokenizer_path, seed=18
    )
    assert first.train.chapter_keys != different_seed.train.chapter_keys


def test_chapter_split_assigns_every_chapter_once(
    synthetic_corpus: Path, synthetic_tokenizer_path: Path
) -> None:
    dataset = _prepared(synthetic_corpus, synthetic_tokenizer_path)
    corpus = load_literary_corpus(synthetic_corpus)
    all_keys = {(chapter.book_id, chapter.chapter_index) for chapter in corpus.chapters()}
    train_keys = dataset.train.chapter_keys
    validation_keys = dataset.validation.chapter_keys
    assert not train_keys.intersection(validation_keys)
    assert train_keys | validation_keys == all_keys
    assert dataset.train.book_ids == {book.book_id for book in corpus.books}
    assert dataset.validation.book_ids == {book.book_id for book in corpus.books}


def test_book_split_keeps_whole_books_separate(
    synthetic_corpus: Path, synthetic_tokenizer_path: Path
) -> None:
    dataset = _prepared(
        synthetic_corpus, synthetic_tokenizer_path, split="book"
    )
    corpus = load_literary_corpus(synthetic_corpus)
    all_books = {book.book_id for book in corpus.books}
    assert dataset.train.book_ids
    assert dataset.validation.book_ids
    assert not dataset.train.book_ids.intersection(dataset.validation.book_ids)
    assert dataset.train.book_ids | dataset.validation.book_ids == all_books
    assert dataset.train.chapter_keys
    assert dataset.validation.chapter_keys
    assert not dataset.train.chapter_keys.intersection(
        dataset.validation.chapter_keys
    )

    chapters = {
        (chapter.book_id, chapter.chapter_index): chapter
        for chapter in corpus.chapters()
    }
    for split, books in (
        (dataset.train, dataset.train.book_ids),
        (dataset.validation, dataset.validation.book_ids),
    ):
        for key in split.chapter_keys:
            assert chapters[key].book_id in books


@pytest.mark.parametrize(
    "length, windows, dropped_tail, single",
    [
        (0, 0, 0, False),
        (1, 0, 0, True),
        (2, 1, 0, False),
        (4, 1, 0, False),
        (5, 1, 0, False),
        (6, 1, 1, False),
        (7, 2, 0, False),
        (9, 2, 0, False),
        (10, 2, 0, False),
        (11, 2, 1, False),
        (12, 3, 0, False),
    ],
)
def test_disjoint_window_plan_never_crosses_boundaries(
    length: int, windows: int, dropped_tail: int, single: bool
) -> None:
    plan = window_paragraph_tokens(tuple(range(100, 100 + length)), context_length=4)
    assert len(plan.windows) == windows
    assert plan.dropped_tail_tokens == dropped_tail
    assert plan.single_token_excluded is single
    assert plan.empty is (length == 0)
    for window in plan.windows:
        assert 2 <= len(window) <= 5
    if windows:
        flattened = tuple(token for window in plan.windows for token in window)
        expected = tuple(range(100, 100 + length - dropped_tail))
        assert flattened == expected


def test_tokenizer_verification_accepts_bpe_2048_and_checks_explicit_size(
    synthetic_tokenizer_path: Path, tmp_path: Path
) -> None:
    reference = load_verified_tokenizer(synthetic_tokenizer_path)
    assert reference.vocab_size == 2048
    assert reference.special_token_id(PAD_TOKEN) == 256

    with pytest.raises(DatasetError, match="vocabulary size"):
        load_verified_tokenizer(synthetic_tokenizer_path, expected_vocab_size=2047)

    missing = tmp_path / "missing.json"
    with pytest.raises(DatasetError, match="does not exist"):
        load_verified_tokenizer(missing)

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not json", encoding="utf-8")
    with pytest.raises(DatasetError, match="serialization validation|not valid JSON"):
        load_verified_tokenizer(corrupt)



def test_tokenizer_verification_accepts_bpe_4096_by_default(
    synthetic_tokenizer_4096_path: Path,
) -> None:
    reference = load_verified_tokenizer(synthetic_tokenizer_4096_path)

    assert reference.vocab_size == 4096
    assert reference.special_token_id(PAD_TOKEN) == 256

    with pytest.raises(DatasetError, match="vocabulary size"):
        load_verified_tokenizer(
            synthetic_tokenizer_4096_path,
            expected_vocab_size=2048,
        )


def test_chapter_packing_fewer_windows_and_allows_sep_in_streams(
    synthetic_corpus: Path, synthetic_tokenizer_path: Path
) -> None:
    paragraph_dataset = _prepared(synthetic_corpus, synthetic_tokenizer_path)
    chapter_dataset = _prepared(
        synthetic_corpus, synthetic_tokenizer_path, packing_scope="chapter"
    )
    assert chapter_dataset.config.packing_scope == "chapter"
    assert chapter_dataset.statistics["separator_tokens_inserted"] > 0
    assert chapter_dataset.statistics["packed_tokens"] == (
        chapter_dataset.statistics["total_tokens"]
        + chapter_dataset.statistics["separator_tokens_inserted"]
    )
    paragraph_windows = (
        paragraph_dataset.train.sequence_count
        + paragraph_dataset.validation.sequence_count
    )
    chapter_windows = (
        chapter_dataset.train.sequence_count
        + chapter_dataset.validation.sequence_count
    )
    assert chapter_windows < paragraph_windows
    sep_id = load_verified_tokenizer(synthetic_tokenizer_path).special_token_id(
        SEP_TOKEN
    )
    for split in (chapter_dataset.train, chapter_dataset.validation):
        offset_by_chapter: dict = {}
        for sequence in split.sequences:
            assert sequence.packing_scope == "chapter"
            assert not (set(sequence.tokens) & {256, 257, 258})
            key = (sequence.book_id, sequence.chapter_index)
            offset_by_chapter.setdefault(key, []).append(sequence)
            if sep_id in sequence.tokens:
                assert sep_id in sequence.tokens
        for key, sequences in offset_by_chapter.items():
            ordered = sorted(sequences, key=lambda item: item.window_index)
            flattened = tuple(token for sequence in ordered for token in sequence.tokens)
            assert 2 <= len(flattened)


def test_pack_chapter_stream_inserts_sep_between_nonempty_paragraphs() -> None:
    from novellm.dataset.dataset import CorpusParagraph

    paragraphs = (
        CorpusParagraph(0, "p-1", "paragraph", "ab", 2, (10, 11)),
        CorpusParagraph(1, "p-2", "paragraph", "cd", 2, (12,)),
        CorpusParagraph(2, "p-3", "paragraph", "", 0, ()),
    )
    stream, boundaries, separator_count = pack_chapter_paragraph_tokens(
        paragraphs, sep_token_id=259
    )
    assert stream == (10, 11, 259, 12)
    assert separator_count == 1
    assert boundaries == [(0, 0, 2), (1, 3, 4)]


def test_summary_and_statistics_never_include_paragraph_text(
    synthetic_corpus: Path, synthetic_tokenizer_path: Path
) -> None:
    dataset = _prepared(synthetic_corpus, synthetic_tokenizer_path)
    summary = "\n".join(format_dataset_summary(dataset))
    for paragraph in load_literary_corpus(synthetic_corpus).paragraphs():
        if paragraph.text.strip():
            assert paragraph.text not in summary
    assert dataset.statistics["total_tokens"] == (
        dataset.train.token_count
        + dataset.validation.token_count
        + dataset.statistics["dropped_tokens"]
    )


def test_empty_and_whitespace_paragraphs_are_reported_not_used(
    synthetic_corpus: Path, synthetic_tokenizer_path: Path
) -> None:
    processed = sorted((synthetic_corpus / "processed").glob("*.json"))
    payload = json.loads(processed[0].read_text(encoding="utf-8"))
    payload["chapters"][0]["paragraphs"].append(
        {
            "paragraph_id": "empty",
            "kind": "paragraph",
            "raw_text": "",
            "text": "",
        }
    )
    payload["chapters"][0]["paragraphs"].append(
        {
            "paragraph_id": "space",
            "kind": "paragraph",
            "raw_text": "   ",
            "text": "   ",
        }
    )
    processed[0].write_text(json.dumps(payload), encoding="utf-8")

    dataset = _prepared(synthetic_corpus, synthetic_tokenizer_path)
    assert dataset.statistics["empty_paragraphs"] == 2
    assert dataset.statistics["paragraphs_processed"] == 22
    for split in (dataset.train, dataset.validation):
        for sequence in split.sequences:
            assert sequence.paragraph_id not in ("empty", "space")
