"""Tests for EPUB structure preservation and conservative text extraction."""

from pathlib import Path

import pytest

from novellm.corpus.epub import extract_epub, inspect_epub
from novellm.corpus.io import CorpusError, sha256_file
from tests.fixtures.epub_factory import build_epub2, build_epub3


def test_epub2_combines_split_heading_and_body_documents(tmp_path: Path) -> None:
    source = build_epub2(tmp_path / "lantern.epub")
    original_hash = sha256_file(source)

    book = extract_epub(source, processed_at_utc="2026-01-01T00:00:00Z")

    assert book["schema_version"] == 1
    assert book["metadata"]["title"] == "The Lantern Archive"
    assert book["metadata"]["authors"] == ["A. Fixture"]
    assert book["metadata"]["language"] == "en"
    assert book["source"]["sha256"] == original_hash
    assert book["source"]["size_bytes"] == source.stat().st_size
    assert sha256_file(source) == original_hash
    assert book["extraction_report"]["epub_version"] == "2.0"
    assert book["extraction_report"]["status"] == "ok"
    assert [chapter["title"] for chapter in book["chapters"]] == [
        "Prologue",
        "Chapter One",
        "Chapter Two",
        "Epilogue",
    ]

    chapter = book["chapters"][1]
    assert chapter["source_documents"] == [
        "chapter1_title.xhtml",
        "chapter1_body.xhtml",
    ]
    assert chapter["headings"] == ["Chapter One", "The Quiet Door"]
    assert [paragraph["text"] for paragraph in chapter["paragraphs"]] == [
        "Elowen found the door ajar and the lamp still burning.",
        "She set her satchel on the table, listened to the rain, and waited.",
        "The archive had no clock, so she counted the drops instead.",
        "One line\nand another.",
        "Later that week, the bell rang twice.",
    ]
    assert chapter["scene_breaks"] == [
        {
            "after_paragraph_index": 4,
            "source": "empty structural scene-break element",
        }
    ]
    assert [paragraph["paragraph_id"] for paragraph in chapter["paragraphs"]] == [
        "p-0001",
        "p-0002",
        "p-0003",
        "p-0004",
        "p-0005",
    ]

    skipped = {
        entry["document"] for entry in book["extraction_report"]["skipped_documents"]
    }
    assert "acknowledgments.xhtml" in skipped
    assert "backcover.xhtml" in skipped
    assert "cover.xhtml" in skipped


def test_epub3_navigation_document_works_without_ncx(tmp_path: Path) -> None:
    source = build_epub3(tmp_path / "bells.epub")

    book = extract_epub(source, processed_at_utc="2026-01-01T00:00:00Z")

    assert book["extraction_report"]["epub_version"] == "3.0"
    assert book["extraction_report"]["status"] == "ok"
    assert [chapter["title"] for chapter in book["chapters"]] == [
        "Epigraph",
        "The Truth",
        "Chapter 1: The Field",
        "Chapter 2: The Bell",
        "Epilogue",
    ]
    skipped = {
        entry["document"] for entry in book["extraction_report"]["skipped_documents"]
    }
    assert {"dedication.xhtml", "acknowledgments.xhtml", "about.xhtml"} <= skipped
    assert "nav.xhtml" in skipped


def test_inspection_does_not_write_extracted_text(tmp_path: Path) -> None:
    source = build_epub3(tmp_path / "bells.epub")
    before = sorted(path.name for path in tmp_path.iterdir())

    report = inspect_epub(source)

    assert report["status"] == "ok"
    assert report["metadata"]["title"] == "Bells in the Low Field"
    assert report["spine_document_count"] > 0
    assert "chapters" not in report
    assert sorted(path.name for path in tmp_path.iterdir()) == before


def test_rejects_non_epub_and_missing_sources(tmp_path: Path) -> None:
    text_file = tmp_path / "notes.txt"
    text_file.write_text("not an epub", encoding="utf-8")
    with pytest.raises(CorpusError):
        extract_epub(text_file)
    with pytest.raises(CorpusError):
        extract_epub(tmp_path / "missing.epub")


def test_br_elements_are_preserved_as_line_breaks(tmp_path: Path) -> None:
    source = build_epub2(tmp_path / "lantern.epub")
    book = extract_epub(source)
    texts = [
        paragraph["text"]
        for chapter in book["chapters"]
        for paragraph in chapter["paragraphs"]
    ]
    assert "One line\nand another." in texts
