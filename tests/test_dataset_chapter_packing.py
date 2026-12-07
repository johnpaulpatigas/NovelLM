"""Regression tests for chapter-level token-stream packing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from novellm.corpus.io import sha256_file
from novellm.dataset import (
    TOKENS_FILENAME,
    CorpusChapter,
    CorpusParagraph,
    DatasetError,
    DatasetSplit,
    TokenSequence,
    iter_batches,
    load_prepared_dataset,
    load_verified_tokenizer,
    prepare_dataset,
    save_prepared_dataset,
    validate_prepared_dataset,
)
from novellm.dataset.preparation import (
    _build_split_sequences,
    pack_chapter_paragraph_tokens,
    window_paragraph_tokens,
)
from novellm.tokenizer.special_tokens import SEP_TOKEN
from novellm.training.checkpoint import dataset_fingerprint
from tests.test_dataset_artifacts import _resign, _write_manifest


def _sep_id(tokenizer_path: Path) -> int:
    return load_verified_tokenizer(tokenizer_path).special_token_id(SEP_TOKEN)


def _handcrafted_chapter() -> CorpusChapter:
    paragraphs = (
        CorpusParagraph(0, "p-1", "paragraph", "aa", 2, (101, 102, 103)),
        CorpusParagraph(1, "p-2", "paragraph", "bb", 2, (201, 202)),
        CorpusParagraph(2, "p-3", "paragraph", "", 0, ()),
        CorpusParagraph(3, "p-4", "paragraph", "c", 1, (301,)),
    )
    return CorpusChapter(
        book_id="book-fixture",
        book_title="Fixture",
        chapter_index=0,
        chapter_id="ch-0",
        title="Packed",
        paragraphs=paragraphs,
    )


def test_chapter_window_spans_multiple_paragraphs_and_sep_boundary(
    synthetic_tokenizer_path: Path,
) -> None:
    tokenizer = load_verified_tokenizer(synthetic_tokenizer_path)
    sep_id = tokenizer.special_token_id(SEP_TOKEN)
    chapter = _handcrafted_chapter()
    split, counters = _build_split_sequences(
        (chapter,),
        context_length=4,
        tokenizer=tokenizer,
        split_name="train",
        packing_scope="chapter",
        sep_token_id=sep_id,
    )
    assert counters["empty_paragraphs"] == 1
    assert counters["separator_tokens_inserted"] == 2
    stream, _, _ = pack_chapter_paragraph_tokens(chapter.paragraphs, sep_id)
    assert stream == (101, 102, 103, sep_id, 201, 202, sep_id, 301)

    by_window = {sequence.window_index: sequence for sequence in split.sequences}
    cross = by_window[0]
    assert cross.paragraph_start_index == 0
    assert cross.paragraph_end_index == 1
    assert cross.tokens[3] == sep_id

    sep_window = by_window[1]
    assert sep_window.paragraph_start_index == 1
    assert sep_window.paragraph_end_index == 3
    assert sep_window.tokens[1] == sep_id


def test_chapter_windows_reconstruct_packed_stream_with_optional_tail_drop(
    synthetic_tokenizer_path: Path,
) -> None:
    tokenizer = load_verified_tokenizer(synthetic_tokenizer_path)
    sep_id = tokenizer.special_token_id(SEP_TOKEN)
    chapter = CorpusChapter(
        book_id="book-fixture",
        book_title="Fixture",
        chapter_index=1,
        chapter_id="ch-1",
        title="Tail",
        paragraphs=(
            CorpusParagraph(0, "p-1", "paragraph", "x", 1, tuple(range(300, 320))),
        ),
    )
    stream, _, _ = pack_chapter_paragraph_tokens(chapter.paragraphs, sep_id)
    plan = window_paragraph_tokens(stream, context_length=4)
    split, _ = _build_split_sequences(
        (chapter,),
        context_length=4,
        tokenizer=tokenizer,
        split_name="train",
        packing_scope="chapter",
        sep_token_id=sep_id,
    )
    ordered = sorted(split.sequences, key=lambda item: item.window_index)
    flattened = tuple(token for sequence in ordered for token in sequence.tokens)
    covered = sum(len(sequence.tokens) for sequence in ordered)
    assert 0 <= len(stream) - covered <= 1
    assert flattened == stream[:covered]
    assert plan.dropped_tail_tokens == len(stream) - covered


def test_single_token_paragraph_contributes_inside_chapter_stream(
    synthetic_tokenizer_path: Path,
) -> None:
    tokenizer = load_verified_tokenizer(synthetic_tokenizer_path)
    sep_id = tokenizer.special_token_id(SEP_TOKEN)
    chapter = CorpusChapter(
        book_id="book-fixture",
        book_title="Fixture",
        chapter_index=2,
        chapter_id="ch-2",
        title="Single",
        paragraphs=(
            CorpusParagraph(0, "p-1", "paragraph", "a", 1, (401, 402)),
            CorpusParagraph(1, "p-2", "paragraph", "b", 1, (501,)),
            CorpusParagraph(2, "p-3", "paragraph", "c", 1, (601, 602)),
        ),
    )
    split, counters = _build_split_sequences(
        (chapter,),
        context_length=4,
        tokenizer=tokenizer,
        split_name="train",
        packing_scope="chapter",
        sep_token_id=sep_id,
    )
    assert counters["single_token_paragraphs"] == 0
    assert split.sequences
    stream, _, separator_count = pack_chapter_paragraph_tokens(
        chapter.paragraphs, sep_id
    )
    assert stream == (401, 402, sep_id, 501, sep_id, 601, 602)
    assert separator_count == 2


def test_sep_target_receives_loss_mask(
    synthetic_tokenizer_path: Path,
) -> None:
    sep_id = _sep_id(synthetic_tokenizer_path)
    sequence = TokenSequence(
        sequence_id=0,
        tokens=(500, sep_id, 501),
        book_id="book-fixture",
        book_title="Fixture",
        chapter_index=0,
        chapter_id="ch-0",
        chapter_title="Packed",
        paragraph_index=0,
        paragraph_id="p-1",
        kind="paragraph",
        original_text_length=1,
        raw_text_length=1,
        paragraph_token_count=3,
        window_index=0,
        window_count=1,
        tokenizer_id="test",
        tokenizer_version="1",
        packing_scope="chapter",
        paragraph_start_index=0,
        paragraph_end_index=0,
    )
    batch = next(
        iter_batches(
            DatasetSplit("train", (sequence,)),
            batch_size=1,
            context_length=2,
            pad_token_id=256,
            shuffle=False,
        )
    )
    assert batch.target_ids[0][0] == sep_id
    assert batch.loss_mask[0][0] == 1


def test_v1_paragraph_dataset_rejects_sep_in_stored_tokens(
    synthetic_corpus: Path,
    synthetic_tokenizer_path: Path,
    tmp_path: Path,
) -> None:
    directory = tmp_path / "paragraph-v1"
    dataset = prepare_dataset(synthetic_corpus, synthetic_tokenizer_path, context_length=16)
    save_prepared_dataset(
        dataset, directory, created_at_utc="2026-01-01T00:00:00Z"
    )
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["format_version"] == 1

    tokens_path = directory / "train" / TOKENS_FILENAME
    sep_id = _sep_id(synthetic_tokenizer_path)
    payload = bytearray(tokens_path.read_bytes())
    payload[4:8] = int(sep_id).to_bytes(4, "little")
    tokens_path.write_bytes(bytes(payload))
    manifest["splits"]["train"]["tokens_sha256"] = sha256_file(tokens_path)
    _write_manifest(manifest_path, _resign(manifest))
    with pytest.raises(DatasetError, match="special-token ID"):
        load_prepared_dataset(directory)


def test_inconsistent_chapter_separator_manifest_is_rejected(
    synthetic_corpus: Path,
    synthetic_tokenizer_path: Path,
    tmp_path: Path,
) -> None:
    directory = tmp_path / "chapter-bad-sep"
    dataset = prepare_dataset(
        synthetic_corpus,
        synthetic_tokenizer_path,
        context_length=16,
        packing_scope="chapter",
    )
    save_prepared_dataset(
        dataset, directory, created_at_utc="2026-01-01T00:00:00Z"
    )
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sequence_preparation"]["paragraph_separator_token_id"] = 258
    _write_manifest(manifest_path, _resign(manifest))
    with pytest.raises(DatasetError, match="paragraph_separator_token_id"):
        load_prepared_dataset(directory)


def test_validate_statistics_after_reload_paragraph_and_chapter(
    synthetic_corpus: Path,
    synthetic_tokenizer_path: Path,
    tmp_path: Path,
) -> None:
    for packing_scope, name in (("paragraph", "paragraph"), ("chapter", "chapter")):
        directory = tmp_path / name
        dataset = prepare_dataset(
            synthetic_corpus,
            synthetic_tokenizer_path,
            context_length=16,
            packing_scope=packing_scope,
        )
        save_prepared_dataset(
            dataset, directory, created_at_utc="2026-01-01T00:00:00Z"
        )
        reloaded = load_prepared_dataset(directory)
        report = validate_prepared_dataset(
            reloaded,
            corpus_dir=synthetic_corpus,
            tokenizer_path=synthetic_tokenizer_path,
        )
        assert report["status"] == "ok", report["errors"]
        assert report["errors"] == []


def test_paragraph_and_chapter_fingerprints_and_dataset_ids_differ(
    synthetic_corpus: Path,
    synthetic_tokenizer_path: Path,
    tmp_path: Path,
) -> None:
    paragraph = prepare_dataset(
        synthetic_corpus,
        synthetic_tokenizer_path,
        context_length=16,
        seed=17,
        packing_scope="paragraph",
    )
    chapter = prepare_dataset(
        synthetic_corpus,
        synthetic_tokenizer_path,
        context_length=16,
        seed=17,
        packing_scope="chapter",
    )
    assert dataset_fingerprint(paragraph) != dataset_fingerprint(chapter)

    paragraph_manifest = save_prepared_dataset(
        paragraph, tmp_path / "paragraph-fp", created_at_utc="2026-01-01T00:00:00Z"
    )
    chapter_manifest = save_prepared_dataset(
        chapter, tmp_path / "chapter-fp", created_at_utc="2026-01-01T00:00:00Z"
    )
    paragraph_id = json.loads(paragraph_manifest.read_text(encoding="utf-8"))["dataset_id"]
    chapter_id = json.loads(chapter_manifest.read_text(encoding="utf-8"))["dataset_id"]
    assert paragraph_id != chapter_id
    assert chapter.statistics["packed_tokens"] == (
        chapter.statistics["total_tokens"]
        + chapter.statistics["separator_tokens_inserted"]
    )