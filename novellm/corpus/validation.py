"""Structural and literary-content validation for processed books."""

import re
from collections import Counter
from typing import Any, Dict, List, Mapping, Optional

from novellm.corpus.io import CorpusError, utc_now_iso
from novellm.corpus.models import (
    CONTENT_ROLES,
    ERROR,
    INFO,
    ROLE_NARRATIVE,
    ROLE_STRUCTURAL,
    ROLE_SUPPLEMENTARY,
    ROLE_UNKNOWN,
    SCHEMA_VERSION,
    WARNING,
    issue_status,
    make_issue,
)

_REQUIRED_TOP_LEVEL = (
    "schema_version",
    "book_id",
    "metadata",
    "source",
    "provenance",
    "chapters",
    "extraction_report",
    "validation",
    "statistics",
    "processed_at_utc",
    "configuration",
)
_CONTROL_CHARACTER_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_REPEATED_WHITESPACE_RE = re.compile(r"[ \t]{2,}|\n{3,}")
_SUSPICIOUS_MARKUP_RE = re.compile(
    r"</?[A-Za-z][^>]*>|"
    r"&(?:[a-zA-Z][a-zA-Z0-9]{1,}|#\d+|#x[0-9a-fA-F]+);|"
    r"\b(?:class|style|href|src)\s*="
)
_HEX_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_NAVIGATION_RESIDUE = {
    "contents",
    "table of contents",
    "cover",
    "title page",
    "copyright",
    "navigation",
}


def validate_book(
    book: Mapping[str, Any],
    *,
    short_chapter_words: int = 50,
    long_paragraph_characters: int = 12000,
    validated_at_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Return validation status and issues without deleting suspicious content."""
    issues: List[Dict[str, Any]] = []
    issues.extend(_validate_schema(book))
    if not isinstance(book, Mapping):
        return {
            "status": ERROR,
            "validated_at_utc": validated_at_utc or utc_now_iso(),
            "issues": issues,
        }

    chapters = book.get("chapters")
    if isinstance(chapters, list):
        _validate_content(
            book,
            chapters,
            issues,
            short_chapter_words=short_chapter_words,
            long_paragraph_characters=long_paragraph_characters,
        )
    return {
        "status": issue_status(issues),
        "validated_at_utc": validated_at_utc or utc_now_iso(),
        "issues": issues,
    }


def _validate_schema(book: Any) -> List[Dict[str, Any]]:
    issues: List[Dict[str, Any]] = []
    if not isinstance(book, Mapping):
        return [make_issue(ERROR, "invalid_book_schema", "Processed book must be an object.")]
    missing = [key for key in _REQUIRED_TOP_LEVEL if key not in book]
    if missing:
        issues.append(
            make_issue(
                ERROR,
                "missing_book_fields",
                "Processed book is missing required fields: {}.".format(", ".join(missing)),
            )
        )
    if book.get("schema_version") != SCHEMA_VERSION:
        issues.append(
            make_issue(
                ERROR,
                "unsupported_book_schema",
                "Unsupported processed-book schema version {!r}; expected {}.".format(
                    book.get("schema_version"), SCHEMA_VERSION
                ),
            )
        )
    if not isinstance(book.get("book_id"), str) or not book.get("book_id"):
        issues.append(make_issue(ERROR, "invalid_book_id", "book_id must be a non-empty string."))
    metadata = book.get("metadata")
    if not isinstance(metadata, Mapping):
        issues.append(make_issue(ERROR, "invalid_metadata", "metadata must be an object."))
    source = book.get("source")
    if not isinstance(source, Mapping):
        issues.append(make_issue(ERROR, "invalid_source", "source must be an object."))
    else:
        if not isinstance(source.get("filename"), str) or not source.get("filename"):
            issues.append(
                make_issue(ERROR, "invalid_source_filename", "source.filename is missing.")
            )
        if not isinstance(source.get("sha256"), str) or not _HEX_SHA256_RE.match(
            str(source.get("sha256", ""))
        ):
            issues.append(
                make_issue(ERROR, "invalid_source_hash", "source.sha256 must be 64 lowercase hex characters.")
            )
        if not isinstance(source.get("size_bytes"), int) or isinstance(
            source.get("size_bytes"), bool
        ):
            issues.append(
                make_issue(ERROR, "invalid_source_size", "source.size_bytes must be an integer.")
            )
    if not isinstance(book.get("chapters"), list):
        issues.append(make_issue(ERROR, "invalid_chapters", "chapters must be an array."))
    if not isinstance(book.get("extraction_report"), Mapping):
        issues.append(
            make_issue(ERROR, "invalid_extraction_report", "extraction_report must be an object.")
        )
    if not isinstance(book.get("configuration"), Mapping):
        issues.append(
            make_issue(ERROR, "invalid_configuration", "configuration must be an object.")
        )
    return issues


def _validate_content(
    book: Mapping[str, Any],
    chapters: List[Any],
    issues: List[Dict[str, Any]],
    *,
    short_chapter_words: int,
    long_paragraph_characters: int,
) -> None:
    metadata = book.get("metadata") if isinstance(book.get("metadata"), Mapping) else {}
    if not metadata.get("title"):
        issues.append(
            make_issue(WARNING, "missing_title", "Book metadata has no title.")
        )
    if not chapters:
        issues.append(make_issue(ERROR, "empty_book", "Book contains no chapters."))

    extraction = (
        book.get("extraction_report")
        if isinstance(book.get("extraction_report"), Mapping)
        else {}
    )
    for document in extraction.get("missing_documents", []) or []:
        issues.append(
            make_issue(
                WARNING,
                "missing_source_document",
                "A table-of-contents source document was missing.",
                location=str(document),
            )
        )

    titles: Dict[str, str] = {}
    previous_start: Optional[int] = None
    previous_end: Optional[int] = None
    chapter_ids = set()
    for chapter_index, chapter in enumerate(chapters, start=1):
        if not isinstance(chapter, Mapping):
            issues.append(
                make_issue(
                    ERROR,
                    "invalid_chapter",
                    "Chapter {} is not an object.".format(chapter_index),
                )
            )
            continue
        chapter_id = str(chapter.get("chapter_id") or "ch-{:04d}".format(chapter_index))
        location = "chapter:{}".format(chapter_id)
        content_role = chapter.get("content_role", ROLE_NARRATIVE)
        if content_role not in CONTENT_ROLES:
            issues.append(
                make_issue(
                    ERROR,
                    "invalid_content_role",
                    "Invalid content_role {!r}.".format(content_role),
                    location=location,
                )
            )
            content_role = ROLE_UNKNOWN
        elif content_role == ROLE_UNKNOWN:
            issues.append(
                make_issue(
                    WARNING,
                    "unknown_content_role",
                    "Section could not be confidently classified and requires review.",
                    location=location,
                )
            )
        if chapter_id in chapter_ids:
            issues.append(
                make_issue(ERROR, "duplicate_chapter_id", "Duplicate chapter ID.", location=location)
            )
        chapter_ids.add(chapter_id)
        title = chapter.get("title")
        title_key = str(title).strip().casefold() if title else ""
        if title_key:
            if title_key in titles:
                issues.append(
                    make_issue(
                        WARNING,
                        "duplicate_chapter_title",
                        "Chapter title duplicates chapter {}.".format(titles[title_key]),
                        location=location,
                    )
                )
            else:
                titles[title_key] = chapter_id
        elif not chapter.get("headings"):
            issues.append(
                make_issue(
                    WARNING,
                    "missing_chapter_title",
                    "Chapter has no title or extracted heading.",
                    location=location,
                )
            )

        start_index = chapter.get("spine_start_index")
        end_index = chapter.get("spine_end_index")
        if isinstance(start_index, int) and not isinstance(start_index, bool):
            if previous_start is not None:
                out_of_order = start_index < previous_start
                if not out_of_order and start_index == previous_start:
                    same_span = (
                        isinstance(end_index, int)
                        and not isinstance(end_index, bool)
                        and previous_end is not None
                        and end_index == previous_end
                    )
                    out_of_order = not same_span
                if out_of_order:
                    issues.append(
                        make_issue(
                            WARNING,
                            "reading_order_anomaly",
                            "Chapter spine start does not increase in reading order.",
                            location=location,
                        )
                    )
            previous_start = start_index
            if isinstance(end_index, int) and not isinstance(end_index, bool):
                previous_end = end_index

        source_documents = chapter.get("source_documents")
        if not isinstance(source_documents, list) or not source_documents:
            issues.append(
                make_issue(
                    ERROR,
                    "missing_chapter_source",
                    "Chapter has no source documents.",
                    location=location,
                )
            )

        paragraphs = chapter.get("paragraphs")
        if not isinstance(paragraphs, list):
            issues.append(
                make_issue(
                    ERROR,
                    "invalid_paragraphs",
                    "Chapter paragraphs must be an array.",
                    location=location,
                )
            )
            continue
        if not paragraphs:
            if content_role not in (ROLE_STRUCTURAL, ROLE_SUPPLEMENTARY):
                issues.append(
                    make_issue(ERROR, "empty_chapter", "Chapter contains no paragraphs.", location=location)
                )
            continue
        _validate_paragraphs(
            paragraphs,
            chapter_id,
            issues,
            long_paragraph_characters=long_paragraph_characters,
        )
        words = sum(_word_count(paragraph) for paragraph in paragraphs if isinstance(paragraph, Mapping))
        if content_role == ROLE_NARRATIVE and words < short_chapter_words:
            issues.append(
                make_issue(
                    WARNING,
                    "short_chapter",
                    "Chapter has only {} words.".format(words),
                    location=location,
                )
            )

    if issues:
        # Keep validation deterministic and easy to scan.
        issues.sort(key=lambda issue: (issue.get("severity", ""), issue.get("code", "")))


def _validate_paragraphs(
    paragraphs: List[Any],
    chapter_id: str,
    issues: List[Dict[str, Any]],
    *,
    long_paragraph_characters: int,
) -> None:
    seen_ids = set()
    long_text_counts: Counter = Counter()
    for paragraph_index, paragraph in enumerate(paragraphs, start=1):
        if not isinstance(paragraph, Mapping):
            issues.append(
                make_issue(
                    ERROR,
                    "invalid_paragraph",
                    "Paragraph {} is not an object.".format(paragraph_index),
                    location="chapter:{}".format(chapter_id),
                )
            )
            continue
        paragraph_id = str(paragraph.get("paragraph_id") or "p-{:04d}".format(paragraph_index))
        location = "chapter:{}:{}".format(chapter_id, paragraph_id)
        if paragraph_id in seen_ids:
            issues.append(
                make_issue(
                    ERROR, "duplicate_paragraph_id", "Duplicate paragraph ID.", location=location
                )
            )
        seen_ids.add(paragraph_id)
        text = paragraph.get("text")
        if not isinstance(text, str) or not text.strip():
            issues.append(
                make_issue(ERROR, "empty_paragraph", "Paragraph text is empty.", location=location)
            )
            continue
        if "raw_text" in paragraph and not isinstance(paragraph.get("raw_text"), str):
            issues.append(
                make_issue(
                    ERROR,
                    "invalid_raw_text",
                    "Paragraph raw_text must be a string.",
                    location=location,
                )
            )
        if _CONTROL_CHARACTER_RE.search(text):
            issues.append(
                make_issue(
                    WARNING,
                    "control_character",
                    "Paragraph contains an unexpected control character.",
                    location=location,
                )
            )
        if "\ufffd" in text:
            issues.append(
                make_issue(
                    WARNING,
                    "replacement_character",
                    "Paragraph contains U+FFFD REPLACEMENT CHARACTER.",
                    location=location,
                )
            )
        if _REPEATED_WHITESPACE_RE.search(text):
            issues.append(
                make_issue(
                    WARNING,
                    "excessive_whitespace",
                    "Paragraph contains repeated whitespace.",
                    location=location,
                )
            )
        if _SUSPICIOUS_MARKUP_RE.search(text):
            issues.append(
                make_issue(
                    WARNING,
                    "suspicious_markup",
                    "Paragraph contains possible HTML or CSS residue.",
                    location=location,
                )
            )
        if len(text) > long_paragraph_characters:
            issues.append(
                make_issue(
                    WARNING,
                    "long_paragraph",
                    "Paragraph has {} characters.".format(len(text)),
                    location=location,
                )
            )
        if text.strip().casefold() in _NAVIGATION_RESIDUE and len(text.strip()) <= 60:
            issues.append(
                make_issue(
                    WARNING,
                    "navigation_residue",
                    "Paragraph resembles navigation or front-matter text.",
                    location=location,
                )
            )
        folded = text.strip().casefold()
        if len(folded) >= 120:
            long_text_counts[folded] += 1

    for count in long_text_counts.values():
        if count > 1:
            issues.append(
                make_issue(
                    WARNING,
                    "duplicate_paragraph",
                    "{} identical long paragraphs appear in one chapter.".format(count),
                    location="chapter:{}".format(chapter_id),
                )
            )


def _word_count(paragraph: Mapping[str, Any]) -> int:
    text = paragraph.get("text")
    if not isinstance(text, str):
        return 0
    pattern = re.compile(r"[^\W\d_]+(?:['\u2019\-][^\W\d_]+)*", re.UNICODE)
    return len(pattern.findall(text))


def load_and_validate(path: Any) -> Dict[str, Any]:
    """Load one processed JSON file and validate it."""
    from novellm.corpus.io import read_json

    try:
        book = read_json(path)
    except CorpusError:
        raise
    if not isinstance(book, dict):
        raise CorpusError("Processed book {} is not a JSON object.".format(path))
    validation = validate_book(book)
    book["validation"] = validation
    return book
