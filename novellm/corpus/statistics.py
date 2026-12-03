"""Reproducible literary corpus statistics over preserved paragraph text."""

import re
import unicodedata
from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, Optional

_WORD_RE = re.compile(r"[^\W\d_]+(?:['\u2019\-][^\W\d_]+)*", re.UNICODE)
_ASCII_WHITESPACE_RE = re.compile(r"\s")
_QUOTE_CHARACTERS = ('"', "'", "\u201c", "\u201d", "\u2018", "\u2019")


def word_tokens(text: str) -> List[str]:
    """Tokenize English words with internal apostrophes/hyphens; digits excluded."""
    return _WORD_RE.findall(text)


def book_statistics(book: Mapping[str, Any]) -> Dict[str, Any]:
    """Compute deterministic statistics for one processed book."""
    chapters = book.get("chapters") if isinstance(book.get("chapters"), list) else []
    word_counter: Counter = Counter()
    punctuation_counter: Counter = Counter()
    unicode_counter: Counter = Counter()
    word_count = 0
    character_count = 0
    non_whitespace_character_count = 0
    paragraph_count = 0
    chapter_word_counts: List[int] = []
    paragraph_word_counts: List[int] = []
    paragraph_character_counts: List[int] = []

    for chapter in chapters:
        if not isinstance(chapter, Mapping):
            continue
        paragraphs = chapter.get("paragraphs")
        if not isinstance(paragraphs, list):
            continue
        chapter_words = 0
        for paragraph in paragraphs:
            if not isinstance(paragraph, Mapping):
                continue
            text = paragraph.get("text")
            if not isinstance(text, str):
                continue
            paragraph_count += 1
            words = word_tokens(text)
            word_count += len(words)
            chapter_words += len(words)
            word_counter.update(word.casefold() for word in words)
            character_count += len(text)
            non_whitespace_character_count += len(_ASCII_WHITESPACE_RE.sub("", text))
            paragraph_word_counts.append(len(words))
            paragraph_character_counts.append(len(text))
            for character in text:
                category = unicodedata.category(character)
                if category.startswith("P"):
                    punctuation_counter[character] += 1
                if ord(character) > 127:
                    unicode_counter[character] += 1
        chapter_word_counts.append(chapter_words)

    extraction = book.get("extraction_report")
    extraction = extraction if isinstance(extraction, Mapping) else {}
    validation = book.get("validation")
    validation = validation if isinstance(validation, Mapping) else {}
    return {
        "chapter_count": len(chapters),
        "paragraph_count": paragraph_count,
        "word_count": word_count,
        "character_count": character_count,
        "non_whitespace_character_count": non_whitespace_character_count,
        "average_words_per_paragraph": _average(word_count, paragraph_count),
        "average_paragraphs_per_chapter": _average(paragraph_count, len(chapters)),
        "minimum_chapter_words": min(chapter_word_counts) if chapter_word_counts else None,
        "maximum_chapter_words": max(chapter_word_counts) if chapter_word_counts else None,
        "minimum_paragraph_words": min(paragraph_word_counts) if paragraph_word_counts else None,
        "maximum_paragraph_words": max(paragraph_word_counts) if paragraph_word_counts else None,
        "minimum_paragraph_characters": (
            min(paragraph_character_counts) if paragraph_character_counts else None
        ),
        "maximum_paragraph_characters": (
            max(paragraph_character_counts) if paragraph_character_counts else None
        ),
        "vocabulary_size": len(word_counter),
        "most_frequent_words": _top_counter(word_counter, 25),
        "most_frequent_punctuation": _top_counter(punctuation_counter, 25),
        "quotation_mark_frequency": {
            character: punctuation_counter.get(character, 0)
            for character in _QUOTE_CHARACTERS
        },
        "non_ascii_character_count": sum(unicode_counter.values()),
        "unicode_character_distribution": _unicode_distribution(unicode_counter, 100),
        "extraction_issue_counts": _issue_counts(extraction.get("issues", [])),
        "validation_issue_counts": _issue_counts(validation.get("issues", [])),
    }


def corpus_statistics(books: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    """Compute aggregate statistics from all processed books."""
    book_list = [book for book in books if isinstance(book, Mapping)]
    word_counter: Counter = Counter()
    punctuation_counter: Counter = Counter()
    unicode_counter: Counter = Counter()
    chapter_word_counts: List[int] = []
    paragraph_word_counts: List[int] = []
    summaries: List[Dict[str, Any]] = []
    extraction_issues: List[Any] = []
    validation_issues: List[Any] = []
    total_words = 0
    total_characters = 0
    total_non_whitespace = 0
    total_chapters = 0
    total_paragraphs = 0

    for book in book_list:
        stats = book_statistics(book)
        total_words += stats["word_count"]
        total_characters += stats["character_count"]
        total_non_whitespace += stats["non_whitespace_character_count"]
        total_chapters += stats["chapter_count"]
        total_paragraphs += stats["paragraph_count"]
        metadata = book.get("metadata") if isinstance(book.get("metadata"), Mapping) else {}
        summaries.append(
            {
                "book_id": book.get("book_id"),
                "title": metadata.get("title"),
                "chapter_count": stats["chapter_count"],
                "paragraph_count": stats["paragraph_count"],
                "word_count": stats["word_count"],
                "character_count": stats["character_count"],
                "vocabulary_size": stats["vocabulary_size"],
            }
        )
        extraction = book.get("extraction_report")
        if isinstance(extraction, Mapping):
            extraction_issues.extend(extraction.get("issues", []) or [])
        validation = book.get("validation")
        if isinstance(validation, Mapping):
            validation_issues.extend(validation.get("issues", []) or [])

        for chapter in book.get("chapters", []) or []:
            if not isinstance(chapter, Mapping):
                continue
            chapter_words = 0
            for paragraph in chapter.get("paragraphs", []) or []:
                if not isinstance(paragraph, Mapping):
                    continue
                text = paragraph.get("text")
                if not isinstance(text, str):
                    continue
                words = word_tokens(text)
                chapter_words += len(words)
                word_counter.update(word.casefold() for word in words)
                paragraph_word_counts.append(len(words))
                for character in text:
                    category = unicodedata.category(character)
                    if category.startswith("P"):
                        punctuation_counter[character] += 1
                    if ord(character) > 127:
                        unicode_counter[character] += 1
            chapter_word_counts.append(chapter_words)

    summaries.sort(key=lambda summary: str(summary.get("book_id")))
    return {
        "book_count": len(book_list),
        "chapter_count": total_chapters,
        "paragraph_count": total_paragraphs,
        "word_count": total_words,
        "character_count": total_characters,
        "non_whitespace_character_count": total_non_whitespace,
        "average_words_per_paragraph": _average(total_words, total_paragraphs),
        "average_paragraphs_per_chapter": _average(total_paragraphs, total_chapters),
        "minimum_chapter_words": min(chapter_word_counts) if chapter_word_counts else None,
        "maximum_chapter_words": max(chapter_word_counts) if chapter_word_counts else None,
        "minimum_paragraph_words": min(paragraph_word_counts) if paragraph_word_counts else None,
        "maximum_paragraph_words": max(paragraph_word_counts) if paragraph_word_counts else None,
        "vocabulary_size": len(word_counter),
        "most_frequent_words": _top_counter(word_counter, 50),
        "most_frequent_punctuation": _top_counter(punctuation_counter, 30),
        "quotation_mark_frequency": {
            character: punctuation_counter.get(character, 0)
            for character in _QUOTE_CHARACTERS
        },
        "non_ascii_character_count": sum(unicode_counter.values()),
        "unicode_character_distribution": _unicode_distribution(unicode_counter, 150),
        "extraction_issue_counts": _issue_counts(extraction_issues),
        "validation_issue_counts": _issue_counts(validation_issues),
        "books": summaries,
    }


def _average(total: int, count: int) -> Optional[float]:
    if count == 0:
        return None
    return round(total / count, 4)


def _top_counter(counter: Counter, limit: int) -> List[Dict[str, Any]]:
    ordered = sorted(counter.items(), key=lambda item: (-item[1], item[0]))
    return [{"value": value, "count": count} for value, count in ordered[:limit]]


def _unicode_distribution(counter: Counter, limit: int) -> List[Dict[str, Any]]:
    ordered = sorted(counter.items(), key=lambda item: (-item[1], ord(item[0])))
    result: List[Dict[str, Any]] = []
    for character, count in ordered[:limit]:
        result.append(
            {
                "character": character,
                "codepoint": "U+{:04X}".format(ord(character)),
                "name": unicodedata.name(character, "UNKNOWN"),
                "category": unicodedata.category(character),
                "count": count,
            }
        )
    return result


def _issue_counts(issues: Any) -> Dict[str, int]:
    counts = {"error": 0, "warning": 0, "info": 0}
    if not isinstance(issues, list):
        return counts
    for issue in issues:
        if not isinstance(issue, Mapping):
            continue
        severity = issue.get("severity")
        if severity in counts:
            counts[severity] += 1
    return counts
