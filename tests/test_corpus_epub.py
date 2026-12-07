"""Tests for EPUB structure preservation and conservative text extraction."""

from pathlib import Path

import pytest

from novellm.corpus.epub import extract_epub, inspect_epub
from novellm.corpus.io import CorpusError, sha256_file
from novellm.corpus.models import ROLE_NARRATIVE, ROLE_SUPPLEMENTARY

from tests.fixtures.epub_factory import (
    build_epub2,
    build_epub2_drop_cap_and_roman_markers,
    build_epub2_epigraph_chapter,
    build_epub2_epilogue_letter_author_signature,
    build_epub2_epilogue_post_story_section,
    build_epub2_epilogue_publisher_nav,
    build_epub2_single_document_chapters,
    build_epub2_welcome_hub_page,
    build_epub3,
)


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


def test_single_document_intradocument_chapter_markers(tmp_path: Path) -> None:
    source = build_epub2_single_document_chapters(tmp_path / "harbor.epub")
    book = extract_epub(source, processed_at_utc="2026-01-01T00:00:00Z")

    assert [chapter["title"] for chapter in book["chapters"]] == [
        "Prologue",
        "Chapter 1",
        "Chapter 2",
        "Epilogue",
        "About the Author",
        "Also By C. Fixture",
    ]
    assert all(
        chapter["source_documents"] == ["titlepage.xhtml", "main.xhtml"]
        for chapter in book["chapters"]
    )
    assert [chapter["content_role"] for chapter in book["chapters"]] == [
        ROLE_NARRATIVE,
        ROLE_NARRATIVE,
        ROLE_NARRATIVE,
        ROLE_NARRATIVE,
        ROLE_SUPPLEMENTARY,
        ROLE_SUPPLEMENTARY,
    ]

    chapter_one = book["chapters"][1]
    assert [paragraph["text"] for paragraph in chapter_one["paragraphs"]] == [
        "Mara counted lanterns until the harbor master arrived.",
        "She wrote the hour beside the first crate.",
    ]
    assert chapter_one["scene_breaks"] == [
        {
            "after_paragraph_index": 1,
            "source": "empty structural scene-break element",
        }
    ]
    assert [paragraph["paragraph_id"] for paragraph in chapter_one["paragraphs"]] == [
        "p-0001",
        "p-0002",
    ]

    prologue = book["chapters"][0]
    assert prologue["paragraphs"][0]["text"] == (
        "The tide turned before dawn and left the piers shining."
    )
    excluded_text = {
        "Copyright synthetic fixture only.",
        "Publisher blurb for the invented harbor tale.",
        "Dedication to invented readers everywhere.",
    }
    extracted_text = {
        paragraph["text"]
        for chapter in book["chapters"]
        for paragraph in chapter["paragraphs"]
    }
    assert not excluded_text & extracted_text


def test_epigraph_classified_as_supplementary(tmp_path: Path) -> None:
    source = build_epub2_epigraph_chapter(tmp_path / "epigraph.epub")
    book = extract_epub(source)

    chapter = book["chapters"][0]
    assert chapter["title"] == "Epigraph"
    assert chapter["content_role"] == ROLE_SUPPLEMENTARY
    assert chapter["classification_reason"] == "epigraph_section"
    assert [paragraph["text"] for paragraph in chapter["paragraphs"]] == [
        "The invented tide turned quietly.",
        "—E. Fixture",
    ]


def test_welcome_hub_classified_as_supplementary(tmp_path: Path) -> None:
    source = build_epub2_welcome_hub_page(tmp_path / "welcome.epub")
    book = extract_epub(source)

    chapter = book["chapters"][0]
    assert chapter["title"] == "Welcome"
    assert chapter["content_role"] == ROLE_SUPPLEMENTARY
    assert chapter["classification_reason"] == "navigation_hub"
    assert [paragraph["text"] for paragraph in chapter["paragraphs"]] == [
        "Begin Reading",
        "Table of Contents",
        "Copyright Page",
    ]


def test_epilogue_splits_trailing_publisher_navigation(tmp_path: Path) -> None:
    source = build_epub2_epilogue_publisher_nav(tmp_path / "epilogue_nav.epub")
    book = extract_epub(source)

    assert [chapter["title"] for chapter in book["chapters"]] == [
        "Epilogue",
        "Contents",
        "Front Cover Image",
        "Also by N. Fixture",
        "Copyright",
    ]
    assert book["chapters"][0]["content_role"] == ROLE_NARRATIVE
    assert all(chapter["content_role"] == ROLE_SUPPLEMENTARY for chapter in book["chapters"][1:])
    narrative = book["chapters"][0]
    assert [paragraph["text"] for paragraph in narrative["paragraphs"]] == [
        "The harbor lamps burned through the storm.",
        "Mara closed the ledger and walked home alone.",
    ]


def test_drop_cap_and_roman_marker_extraction(tmp_path: Path) -> None:
    source = build_epub2_drop_cap_and_roman_markers(tmp_path / "dropcap.epub")
    book = extract_epub(source, processed_at_utc="2026-01-01T00:00:00Z")

    chapter = book["chapters"][0]
    assert chapter["headings"] == ["i"]
    assert [paragraph["text"] for paragraph in chapter["paragraphs"]] == [
        "On the invented quay the lamps burned low.",
        "The tide rose before dawn.",
        "A standalone italic aside about the harbor bells.",
        "Elowen counted the crates and waited.",
    ]


def test_bibliographic_author_signature_classified_as_supplementary(
    tmp_path: Path,
) -> None:
    source = build_epub2_epilogue_letter_author_signature(tmp_path / "signature.epub")
    book = extract_epub(source, processed_at_utc="2026-01-01T00:00:00Z")

    signature_chapters = [
        chapter
        for chapter in book["chapters"]
        if chapter.get("classification_reason") == "author_biography_title"
        and chapter.get("content_role") == ROLE_SUPPLEMENTARY
    ]
    assert len(signature_chapters) == 1
    signature = signature_chapters[0]
    assert signature["title"] == "Rivers, Morgan"
    assert [paragraph["text"] for paragraph in signature["paragraphs"]] == [
        "Morgan Rivers",
    ]
    narrative_titles = [
        chapter["title"]
        for chapter in book["chapters"]
        if chapter.get("content_role") == ROLE_NARRATIVE
    ]
    assert narrative_titles == ["Epilogue"]


def test_epilogue_splits_post_story_masthead_not_in_story_dateline(
    tmp_path: Path,
) -> None:
    source = build_epub2_epilogue_post_story_section(tmp_path / "dispatch.epub")
    book = extract_epub(source, processed_at_utc="2026-01-01T00:00:00Z")

    assert [chapter["title"] for chapter in book["chapters"]] == [
        "Epilogue",
        "The Lantern Cove Dispatch",
    ]
    assert book["chapters"][0]["content_role"] == ROLE_NARRATIVE
    assert book["chapters"][1]["content_role"] == ROLE_SUPPLEMENTARY

    epilogue_texts = [paragraph["text"] for paragraph in book["chapters"][0]["paragraphs"]]
    assert "The Lantern Cove Dispatch, 15 April 1820" in epilogue_texts
    assert "Mara laughed when the column named her cat the mayor." in epilogue_texts
    assert "At dawn she set her quill to paper and wrote." in epilogue_texts
    assert "The Lantern Cove Dispatch" not in epilogue_texts
    assert "Gentle Reader, the cove remained calm through the storm." not in epilogue_texts

    supplementary = book["chapters"][1]
    supplementary_texts = [paragraph["text"] for paragraph in supplementary["paragraphs"]]
    assert supplementary_texts == [
        "22 April 1820",
        "Gentle Reader, the cove remained calm through the storm.",
        "ALEX FIXTURE learned to read on deck before learning to walk.",
        "The author of twelve invented novels for Test Press lives in Colorado.",
    ]


def test_single_document_chapter_count_unchanged_for_harbor_fixture(
    tmp_path: Path,
) -> None:
    source = build_epub2_single_document_chapters(tmp_path / "harbor.epub")
    book = extract_epub(source)
    narrative_titles = [
        chapter["title"]
        for chapter in book["chapters"]
        if chapter["content_role"] == ROLE_NARRATIVE
    ]
    assert narrative_titles == ["Prologue", "Chapter 1", "Chapter 2", "Epilogue"]


def test_br_elements_are_preserved_as_line_breaks(tmp_path: Path) -> None:
    source = build_epub2(tmp_path / "lantern.epub")
    book = extract_epub(source)
    texts = [
        paragraph["text"]
        for chapter in book["chapters"]
        for paragraph in chapter["paragraphs"]
    ]
    assert "One line\nand another." in texts
