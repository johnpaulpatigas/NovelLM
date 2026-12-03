"""Tests for processed-book validation and reproducible statistics."""

import copy
import tempfile
from pathlib import Path

from novellm.corpus.epub import extract_epub
from novellm.corpus.io import write_json_atomic
from novellm.corpus.statistics import book_statistics, corpus_statistics, word_tokens
from novellm.corpus.validation import load_and_validate, validate_book
from tests.fixtures.epub_factory import build_epub2


def _valid_book(tmp_path: Path):
    book = extract_epub(
        build_epub2(tmp_path / "lantern.epub"),
        processed_at_utc="2026-01-01T00:00:00Z",
    )
    book["validation"] = validate_book(
        book, validated_at_utc="2026-01-01T00:00:00Z"
    )
    return book


def test_valid_fixture_has_no_validation_errors(tmp_path: Path) -> None:
    book = _valid_book(tmp_path)
    assert book["validation"]["status"] in ("ok", "warning")
    assert not [
        issue
        for issue in book["validation"]["issues"]
        if issue["severity"] == "error"
    ]


def test_validation_reports_schema_and_content_problems(tmp_path: Path) -> None:
    book = _valid_book(tmp_path)
    broken = copy.deepcopy(book)
    broken["schema_version"] = 99
    del broken["source"]["sha256"]
    broken["chapters"][0]["paragraphs"] = []
    broken["chapters"][1]["chapter_id"] = broken["chapters"][0]["chapter_id"]

    report = validate_book(broken, validated_at_utc="2026-01-01T00:00:00Z")

    codes = {issue["code"] for issue in report["issues"]}
    assert report["status"] == "error"
    assert "unsupported_book_schema" in codes
    assert "invalid_source_hash" in codes
    assert "empty_chapter" in codes
    assert "duplicate_chapter_id" in codes


def test_validation_flags_raw_markup_and_control_characters(tmp_path: Path) -> None:
    book = _valid_book(tmp_path)
    book["chapters"][0]["paragraphs"][0]["text"] = "<p>bad &amp; text</p>\x00"

    report = validate_book(book)

    codes = {issue["code"] for issue in report["issues"]}
    assert "suspicious_markup" in codes
    assert "control_character" in codes


def test_validation_reports_missing_source_and_reading_order(tmp_path: Path) -> None:
    book = _valid_book(tmp_path)
    book["chapters"][1]["spine_start_index"] = 0

    report = validate_book(book)

    assert "reading_order_anomaly" in {issue["code"] for issue in report["issues"]}


def test_word_tokens_keep_contractions_and_hyphens() -> None:
    assert word_tokens("She couldn't re-enter the room in 1999.") == [
        "She",
        "couldn't",
        "re-enter",
        "the",
        "room",
        "in",
    ]


def test_book_statistics_are_deterministic(tmp_path: Path) -> None:
    book = _valid_book(tmp_path)
    first = book_statistics(book)
    second = book_statistics(book)

    assert first == second
    assert first["chapter_count"] == 4
    assert first["paragraph_count"] == 12
    assert first["word_count"] > 0
    assert first["character_count"] > first["non_whitespace_character_count"]
    assert first["most_frequent_words"]


def test_book_statistics_record_unicode_and_punctuation() -> None:
    book = {
        "chapters": [
            {
                "paragraphs": [
                    {"text": "\u201cElowen\u2019s lantern\u2014still lit.\u201d"},
                ]
            }
        ]
    }
    stats = book_statistics(book)
    assert stats["non_ascii_character_count"] == 4
    assert {item["character"] for item in stats["unicode_character_distribution"]} == {
        "\u201c",
        "\u2019",
        "\u2014",
        "\u201d",
    }
    assert stats["quotation_mark_frequency"]["\u201c"] == 1


def test_corpus_statistics_aggregate_books(tmp_path: Path) -> None:
    book = _valid_book(tmp_path)
    stats = corpus_statistics([book, book])

    assert stats["book_count"] == 2
    assert stats["word_count"] == book_statistics(book)["word_count"] * 2
    assert len(stats["books"]) == 2


def test_load_and_validate_reads_strict_json(tmp_path: Path) -> None:
    book = _valid_book(tmp_path)
    path = write_json_atomic(tmp_path / "book.json", book)
    loaded = load_and_validate(path)
    assert loaded["book_id"] == book["book_id"]
    assert loaded["validation"]["status"] in ("ok", "warning")
