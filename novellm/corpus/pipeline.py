"""Corpus orchestration: inspection, extraction, validation, and statistics."""

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

from novellm.corpus.epub import extract_epub, inspect_epub
from novellm.corpus.io import (
    CorpusError,
    corpus_paths,
    ensure_corpus_dirs,
    read_json,
    sha256_file,
    utc_now_iso,
    write_json_atomic,
)
from novellm.corpus.models import SCHEMA_VERSION, issue_status, make_issue
from novellm.corpus.statistics import book_statistics, corpus_statistics
from novellm.corpus.validation import validate_book

MANIFEST_FILENAME = "books.json"
VALIDATION_REPORT_FILENAME = "validation.json"
STATISTICS_REPORT_FILENAME = "corpus-stats.json"


def inspect_corpus(corpus_dir: Union[str, Path]) -> Dict[str, Any]:
    """Inspect every raw EPUB without extracting or writing novel text."""
    paths = corpus_paths(corpus_dir)
    if not paths["raw"].is_dir():
        raise CorpusError("Raw corpus directory does not exist: {}.".format(paths["raw"]))
    raw_files = sorted(paths["raw"].glob("*.epub"))
    if not raw_files:
        raise CorpusError("No .epub files found in {}.".format(paths["raw"]))
    books = [inspect_epub(path) for path in raw_files]
    status = "error" if any(book["status"] == "error" for book in books) else "ok"
    return {
        "schema_version": SCHEMA_VERSION,
        "raw_file_count": len(books),
        "status": status,
        "books": books,
    }


def process_corpus(
    corpus_dir: Union[str, Path],
    *,
    force: bool = False,
    rights_declaration: Optional[str] = None,
    processed_at_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract all raw EPUBs, validate them, and refresh the external manifest."""
    paths = ensure_corpus_dirs(corpus_dir)
    raw_files = sorted(paths["raw"].glob("*.epub"))
    if not raw_files:
        raise CorpusError("No .epub files found in {}.".format(paths["raw"]))

    timestamp = processed_at_utc or utc_now_iso()
    outcomes: List[Dict[str, Any]] = []
    manifest_books: List[Dict[str, Any]] = []

    for source in raw_files:
        source_hash = sha256_file(source)
        book_id = "book-" + source_hash[:16]
        processed_path = paths["processed"] / "{}.json".format(book_id)

        if processed_path.exists() and not force:
            try:
                existing = read_json(processed_path)
                existing_hash = (
                    existing.get("source", {}).get("sha256")
                    if isinstance(existing, Mapping)
                    else None
                )
            except CorpusError as exc:
                outcomes.append(
                    {
                        "status": "failed",
                        "book_id": book_id,
                        "source": str(source),
                        "error": "Existing processed file is unreadable: {}.".format(exc),
                    }
                )
                manifest_books.append(
                    _failure_manifest_entry(
                        source,
                        source_hash,
                        rights_declaration,
                        "Existing processed file is unreadable: {}.".format(exc),
                    )
                )
                continue
            if existing_hash == source_hash:
                outcomes.append(
                    {
                        "status": "skipped",
                        "book_id": book_id,
                        "source": str(source),
                        "processed": str(processed_path),
                    }
                )
                manifest_books.append(
                    _manifest_entry_from_book(
                        existing,
                        "processed/{}".format(processed_path.name),
                        paths["root"],
                    )
                )
                continue
            error = (
                "Refusing to overwrite {} because its source hash differs; "
                "rerun with --force after reviewing the change.".format(processed_path)
            )
            outcomes.append(
                {
                    "status": "failed",
                    "book_id": book_id,
                    "source": str(source),
                    "error": error,
                }
            )
            manifest_books.append(
                _failure_manifest_entry(source, source_hash, rights_declaration, error)
            )
            continue

        try:
            book = extract_epub(
                source,
                rights_declaration=rights_declaration,
                processed_at_utc=timestamp,
            )
            book["validation"] = validate_book(book)
            book["statistics"] = book_statistics(book)
            write_json_atomic(processed_path, book)
            outcomes.append(
                {
                    "status": "processed",
                    "book_id": book["book_id"],
                    "source": str(source),
                    "processed": str(processed_path),
                    "extraction_status": book["extraction_report"]["status"],
                    "validation_status": book["validation"]["status"],
                }
            )
            manifest_books.append(
                _manifest_entry_from_book(
                    book,
                    "processed/{}".format(processed_path.name),
                    paths["root"],
                )
            )
        except CorpusError as exc:
            outcomes.append(
                {
                    "status": "failed",
                    "book_id": book_id,
                    "source": str(source),
                    "error": str(exc),
                }
            )
            manifest_books.append(
                _failure_manifest_entry(source, source_hash, rights_declaration, str(exc))
            )

    manifest_books.sort(key=lambda entry: str(entry.get("book_id")))
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": timestamp,
        "books": manifest_books,
    }
    manifest_path = paths["metadata"] / MANIFEST_FILENAME
    write_json_atomic(manifest_path, manifest)
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": timestamp,
        "manifest_path": str(manifest_path),
        "processed_count": sum(1 for item in outcomes if item["status"] == "processed"),
        "skipped_count": sum(1 for item in outcomes if item["status"] == "skipped"),
        "failed_count": sum(1 for item in outcomes if item["status"] == "failed"),
        "outcomes": outcomes,
        "manifest": manifest,
    }


def load_manifest(corpus_dir: Union[str, Path]) -> Dict[str, Any]:
    """Load the external corpus manifest."""
    paths = corpus_paths(corpus_dir)
    path = paths["metadata"] / MANIFEST_FILENAME
    if not path.is_file():
        raise CorpusError(
            "Corpus manifest does not exist: {}. Run corpus extract first.".format(path)
        )
    manifest = read_json(path)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA_VERSION:
        raise CorpusError("Corpus manifest has an unsupported schema.")
    if not isinstance(manifest.get("books"), list):
        raise CorpusError("Corpus manifest books must be an array.")
    return manifest


def load_processed_books(corpus_dir: Union[str, Path]) -> List[Dict[str, Any]]:
    """Load all processed books in deterministic filename order."""
    paths = corpus_paths(corpus_dir)
    files = sorted(paths["processed"].glob("*.json"))
    if not files:
        raise CorpusError(
            "No processed books found in {}. Run corpus extract first.".format(
                paths["processed"]
            )
        )
    books: List[Dict[str, Any]] = []
    for path in files:
        book = read_json(path)
        if not isinstance(book, dict):
            raise CorpusError("Processed file is not an object: {}.".format(path))
        if book.get("schema_version") != SCHEMA_VERSION:
            raise CorpusError(
                "Processed file {} has unsupported schema version {!r}.".format(
                    path, book.get("schema_version")
                )
            )
        book["_processed_path"] = str(path)
        books.append(book)
    return books


def run_validation(
    corpus_dir: Union[str, Path], *, validated_at_utc: Optional[str] = None
) -> Dict[str, Any]:
    """Validate processed books, source hashes, and manifest consistency."""
    paths = corpus_paths(corpus_dir)
    timestamp = validated_at_utc or utc_now_iso()
    books = load_processed_books(corpus_dir)
    try:
        manifest: Optional[Dict[str, Any]] = load_manifest(corpus_dir)
    except CorpusError:
        manifest = None

    manifest_by_id = {}
    if manifest is not None:
        for entry in manifest.get("books", []):
            if isinstance(entry, Mapping) and entry.get("book_id"):
                manifest_by_id[str(entry["book_id"])] = entry

    report_books: List[Dict[str, Any]] = []
    all_issues: List[Dict[str, Any]] = []
    manifest_issues: List[Dict[str, Any]] = []
    seen_ids = set()

    for book in books:
        book_id = str(book.get("book_id"))
        seen_ids.add(book_id)
        validation = validate_book(book)
        issues = list(validation.get("issues", []))
        source = book.get("source") if isinstance(book.get("source"), Mapping) else {}
        filename = source.get("filename")
        recorded_hash = source.get("sha256")
        raw_path = paths["raw"] / str(filename) if filename else None
        source_hash_matches: Optional[bool] = None
        if raw_path is not None and raw_path.is_file():
            actual_hash = sha256_file(raw_path)
            source_hash_matches = actual_hash == recorded_hash
            if not source_hash_matches:
                issues.append(
                    make_issue(
                        "error",
                        "source_hash_mismatch",
                        "Processed source SHA-256 does not match the raw EPUB.",
                        location=str(filename),
                    )
                )
        elif raw_path is not None:
            issues.append(
                make_issue(
                    "warning",
                    "missing_raw_source",
                    "Raw EPUB is no longer present in the corpus directory.",
                    location=str(filename),
                )
            )
        if recorded_hash and book_id != "book-" + str(recorded_hash)[:16]:
            issues.append(
                make_issue(
                    "warning",
                    "unstable_book_id",
                    "book_id is not derived from the recorded source hash.",
                    location=book_id,
                )
            )

        manifest_entry = manifest_by_id.get(book_id)
        manifest_consistent = manifest_entry is not None
        if manifest_entry is None:
            issues.append(
                make_issue(
                    "warning",
                    "manifest_missing_book",
                    "Processed book has no entry in metadata/books.json.",
                    location=book_id,
                )
            )
        else:
            if manifest_entry.get("source_sha256") != recorded_hash:
                issues.append(
                    make_issue(
                        "warning",
                        "manifest_hash_mismatch",
                        "Manifest source hash differs from the processed book.",
                        location=book_id,
                    )
                )
                manifest_consistent = False
            if manifest_entry.get("chapter_count") != len(book.get("chapters", []) or []):
                issues.append(
                    make_issue(
                        "warning",
                        "manifest_count_mismatch",
                        "Manifest chapter count differs from the processed book.",
                        location=book_id,
                    )
                )
                manifest_consistent = False

        status = issue_status(issues)
        all_issues.extend(issues)
        report_books.append(
            {
                "book_id": book_id,
                "title": (
                    book.get("metadata", {}).get("title")
                    if isinstance(book.get("metadata"), Mapping)
                    else None
                ),
                "processed_filename": Path(str(book.get("_processed_path"))).name,
                "status": status,
                "source_hash_matches": source_hash_matches,
                "manifest_consistent": manifest_consistent,
                "issues": issues,
            }
        )

    for book_id in sorted(set(manifest_by_id).difference(seen_ids)):
        manifest_issues.append(
            make_issue(
                "warning",
                "manifest_orphan_entry",
                "Manifest entry has no corresponding processed file.",
                location=book_id,
            )
        )

    all_issues.extend(manifest_issues)
    status = issue_status(all_issues)
    report_books.sort(key=lambda entry: str(entry.get("book_id")))
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": timestamp,
        "status": status,
        "book_count": len(report_books),
        "issue_counts": {
            severity: sum(
                1 for issue in all_issues if issue.get("severity") == severity
            )
            for severity in ("error", "warning", "info")
        },
        "manifest_issues": manifest_issues,
        "books": report_books,
    }


def run_statistics(
    corpus_dir: Union[str, Path], *, generated_at_utc: Optional[str] = None
) -> Dict[str, Any]:
    """Recompute corpus statistics from processed paragraph text."""
    books = load_processed_books(corpus_dir)
    for book in books:
        book.pop("_processed_path", None)
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": generated_at_utc or utc_now_iso(),
        "statistics": corpus_statistics(books),
    }


def write_report(
    corpus_dir: Union[str, Path], filename: str, report: Mapping[str, Any]
) -> Path:
    """Write a corpus report atomically under reports/."""
    paths = ensure_corpus_dirs(corpus_dir)
    return write_json_atomic(paths["reports"] / filename, report)


def _manifest_entry_from_book(
    book: Mapping[str, Any], processed_filename: str, corpus_root: Path
) -> Dict[str, Any]:
    metadata = book.get("metadata") if isinstance(book.get("metadata"), Mapping) else {}
    source = book.get("source") if isinstance(book.get("source"), Mapping) else {}
    provenance = book.get("provenance") if isinstance(book.get("provenance"), Mapping) else {}
    statistics = book.get("statistics") if isinstance(book.get("statistics"), Mapping) else {}
    extraction = (
        book.get("extraction_report")
        if isinstance(book.get("extraction_report"), Mapping)
        else {}
    )
    validation = book.get("validation") if isinstance(book.get("validation"), Mapping) else {}
    authors = metadata.get("authors") if isinstance(metadata.get("authors"), list) else []
    extraction_status = extraction.get("status", "unknown")
    validation_status = validation.get("status", "unknown")
    processing_status = (
        "needs_review"
        if "error" in (extraction_status, validation_status)
        else "processed"
    )
    return {
        "book_id": book.get("book_id"),
        "title": metadata.get("title"),
        "author": authors[0] if authors else None,
        "authors": authors,
        "original_filename": source.get("filename"),
        "source_sha256": source.get("sha256"),
        "language": metadata.get("language"),
        "publication": {
            "publisher": metadata.get("publisher"),
            "date": metadata.get("date"),
            "identifier": metadata.get("identifier"),
        },
        "source_format": source.get("format", "epub"),
        "extraction_status": extraction_status,
        "validation_status": validation_status,
        "processing_status": processing_status,
        "processed_filename": processed_filename,
        "rights_declaration": provenance.get("rights_declaration"),
        "chapter_count": len(book.get("chapters", []) or []),
        "paragraph_count": statistics.get("paragraph_count"),
        "word_count": statistics.get("word_count"),
        "character_count": statistics.get("character_count"),
        "processed_at_utc": book.get("processed_at_utc"),
        "corpus_root": str(corpus_root),
    }


def _failure_manifest_entry(
    source: Path,
    source_hash: str,
    rights_declaration: Optional[str],
    error: str,
) -> Dict[str, Any]:
    return {
        "book_id": "book-" + source_hash[:16],
        "title": None,
        "author": None,
        "authors": [],
        "original_filename": source.name,
        "source_sha256": source_hash,
        "language": None,
        "publication": {"publisher": None, "date": None, "identifier": None},
        "source_format": "epub",
        "extraction_status": "error",
        "validation_status": "not-run",
        "processing_status": "failed",
        "processed_filename": None,
        "rights_declaration": rights_declaration,
        "chapter_count": None,
        "paragraph_count": None,
        "word_count": None,
        "character_count": None,
        "processed_at_utc": None,
        "error": error,
    }
