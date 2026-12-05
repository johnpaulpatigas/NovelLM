"""Regression tests for EPUB content classification, HTML extraction, validation, and dataset filtering."""

import json
from pathlib import Path

from ebooklib import epub

from novellm.corpus.epub import extract_epub
from novellm.corpus.models import (
    ROLE_NARRATIVE,
    ROLE_STRUCTURAL,
    ROLE_SUPPLEMENTARY,
    ROLE_UNKNOWN,
)
from novellm.corpus.validation import validate_book
from novellm.dataset.preparation import load_literary_corpus


def _build_synthetic_epub(path: Path) -> Path:
    book = epub.EpubBook()
    book.set_identifier("synthetic-classification-001")
    book.set_title("Synthetic Classification Novel")
    book.set_language("en")
    book.add_author("Test Author")

    # 1. Part-divider document containing only a heading.
    part1 = epub.EpubHtml(title="PART I", file_name="part1.xhtml", lang="en")
    part1.set_content("<html><body><h1>PART I</h1></body></html>")

    # 2. Narrative chapter containing ordinary paragraphs.
    ch1 = epub.EpubHtml(title="Chapter 1", file_name="ch1.xhtml", lang="en")
    ch1.set_content(
        "<html><body><h1>Chapter 1</h1>"
        "<p>The harbor was quiet at dawn.</p>"
        "<p>She walked along the pier and watched the tide.</p>"
        "</body></html>"
    )

    # 3. Narrative document with headings, paragraphs, and nested elements without duplicate text.
    ch2 = epub.EpubHtml(title="Chapter 2", file_name="ch2.xhtml", lang="en")
    ch2.set_content(
        "<html><body><h2>Chapter 2</h2>"
        "<blockquote><p>Quoted nested paragraph.</p></blockquote>"
        "<ul><li><p>First nested list item.</p></li><li>Plain list item.</li></ul>"
        "<p>Normal paragraph after list.</p>"
        "</body></html>"
    )

    # 4. Ambiguous document that must remain unknown (short, no title/heading).
    ambig = epub.EpubHtml(title="", file_name="ambig.xhtml", lang="en")
    ambig.set_content("<html><body><p>123</p></body></html>")

    # 5. Supplementary document containing a table-based Q&A.
    qa = epub.EpubHtml(title="Author Q&A", file_name="qa.xhtml", lang="en")
    qa.set_content(
        "<html><body><h1>Author Q&amp;A</h1>"
        "<table>"
        "<tr><td><b>Q:</b></td><td><p>What inspired this story?</p></td></tr>"
        "<tr><td><b>A:</b></td><td><p>A walk along the coast in autumn.</p></td></tr>"
        "</table></body></html>"
    )

    # 6. Discussion-question document.
    discussion = epub.EpubHtml(title="Discussion Questions", file_name="discussion.xhtml", lang="en")
    discussion.set_content(
        "<html><body><h1>Discussion Questions</h1>"
        "<ol>"
        "<li>Why did the protagonist leave home?</li>"
        "<li>How does the setting shape the ending?</li>"
        "<li>What role does memory play?</li>"
        "</ol></body></html>"
    )

    # 7. Advertisement / book-preview document.
    preview = epub.EpubHtml(title="Preview of Next Novel", file_name="preview.xhtml", lang="en")
    preview.set_content(
        "<html><body><h1>Preview of Next Novel</h1>"
        "<p>Read an excerpt from the upcoming novel available this fall.</p>"
        "</body></html>"
    )

    items = [part1, ch1, ch2, ambig, qa, discussion, preview]
    for item in items:
        book.add_item(item)

    book.toc = tuple(
        epub.Link(item.file_name, item.title, item.file_name.replace(".xhtml", ""))
        for item in items
    )
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", *items]
    epub.write_epub(str(path), book, {})
    return path


def test_classification_extraction_validation_and_dataset_filtering(tmp_path: Path) -> None:
    epub_path = _build_synthetic_epub(tmp_path / "synthetic.epub")
    extracted = extract_epub(epub_path)

    chapters = extracted["chapters"]
    assert len(chapters) == 7

    # Ordering and source-document provenance preserved.
    assert [c["source_documents"][0] for c in chapters] == [
        "part1.xhtml",
        "ch1.xhtml",
        "ch2.xhtml",
        "ambig.xhtml",
        "qa.xhtml",
        "discussion.xhtml",
        "preview.xhtml",
    ]
    assert [c["content_role"] for c in chapters] == [
        ROLE_STRUCTURAL,
        ROLE_NARRATIVE,
        ROLE_NARRATIVE,
        ROLE_UNKNOWN,
        ROLE_SUPPLEMENTARY,
        ROLE_SUPPLEMENTARY,
        ROLE_SUPPLEMENTARY,
    ]

    # 1. Part divider has no paragraphs, only heading.
    assert chapters[0]["paragraphs"] == []
    assert chapters[0]["headings"] == ["PART I"]

    # 3. Nested elements extracted without duplicates.
    ch2_texts = [p["text"] for p in chapters[2]["paragraphs"]]
    assert ch2_texts == [
        "Quoted nested paragraph.",
        "First nested list item.",
        "Plain list item.",
        "Normal paragraph after list.",
    ]

    # 4. Table-based Q&A text extracted cleanly.
    qa_texts = [p["text"] for p in chapters[4]["paragraphs"]]
    assert "What inspired this story?" in qa_texts
    assert "A walk along the coast in autumn." in qa_texts

    # 9. Validation handles structural, supplementary, and unknown roles.
    report = validate_book(extracted, short_chapter_words=1)
    codes = {issue["code"] for issue in report["issues"]}
    assert "empty_chapter" not in codes
    assert "unknown_content_role" in codes
    assert report["status"] == "warning"

    # 8. Dataset preparation excludes structural, supplementary, and unknown by default.
    corpus_dir = tmp_path / "corpus"
    processed_dir = corpus_dir / "processed"
    processed_dir.mkdir(parents=True)
    (processed_dir / f"{extracted['book_id']}.json").write_text(
        json.dumps(extracted), encoding="utf-8"
    )

    loaded = load_literary_corpus(corpus_dir)
    assert loaded.chapter_count == 2
    assert [c.title for c in loaded.chapters()] == ["Chapter 1", "Chapter 2"]
    assert loaded.excluded_role_counts == {
        "structural": 1,
        "supplementary": 3,
        "unknown": 1,
    }
