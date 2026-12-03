"""Local EPUB ingestion and literary corpus preparation for NovelLM."""

from novellm.corpus.epub import extract_epub, inspect_epub
from novellm.corpus.io import CorpusError, default_corpus_dir
from novellm.corpus.pipeline import (
    MANIFEST_FILENAME,
    STATISTICS_REPORT_FILENAME,
    VALIDATION_REPORT_FILENAME,
    inspect_corpus,
    load_manifest,
    load_processed_books,
    process_corpus,
    run_statistics,
    run_validation,
    write_report,
)
from novellm.corpus.statistics import book_statistics, corpus_statistics, word_tokens
from novellm.corpus.validation import validate_book

__all__ = [
    "CorpusError",
    "MANIFEST_FILENAME",
    "STATISTICS_REPORT_FILENAME",
    "VALIDATION_REPORT_FILENAME",
    "book_statistics",
    "corpus_statistics",
    "default_corpus_dir",
    "extract_epub",
    "inspect_corpus",
    "inspect_epub",
    "load_manifest",
    "load_processed_books",
    "process_corpus",
    "run_statistics",
    "run_validation",
    "validate_book",
    "word_tokens",
    "write_report",
]
