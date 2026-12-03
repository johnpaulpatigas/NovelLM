"""Tests for end-to-end external corpus processing and safe replacement."""

import json
import shutil
from pathlib import Path

from novellm.corpus.io import sha256_file
from novellm.corpus.pipeline import (
    MANIFEST_FILENAME,
    STATISTICS_REPORT_FILENAME,
    VALIDATION_REPORT_FILENAME,
    process_corpus,
    run_statistics,
    run_validation,
    write_report,
)
from tests.fixtures.epub_factory import build_epub2, build_epub3


def _prepare_corpus(root: Path) -> Path:
    raw = root / "raw"
    raw.mkdir(parents=True)
    build_epub2(raw / "lantern.epub")
    build_epub3(raw / "bells.epub")
    return root


def test_process_corpus_writes_processed_books_manifest_and_stats(
    tmp_path: Path,
) -> None:
    corpus = _prepare_corpus(tmp_path / "corpus")
    raw_hashes = {
        path.name: sha256_file(path) for path in (corpus / "raw").glob("*.epub")
    }

    result = process_corpus(
        corpus,
        rights_declaration="Original synthetic fixture.",
        processed_at_utc="2026-01-01T00:00:00Z",
    )

    assert result["processed_count"] == 2
    assert result["failed_count"] == 0
    processed_files = sorted((corpus / "processed").glob("*.json"))
    assert len(processed_files) == 2
    for path in processed_files:
        book = json.loads(path.read_text(encoding="utf-8"))
        assert book["schema_version"] == 1
        assert book["provenance"]["rights_declaration"] == "Original synthetic fixture."
        assert book["validation"]["status"] in ("ok", "warning")
        assert book["statistics"]["word_count"] > 0
        assert not list(path.parent.glob(".*.tmp"))

    manifest = json.loads(
        (corpus / "metadata" / MANIFEST_FILENAME).read_text(encoding="utf-8")
    )
    assert manifest["schema_version"] == 1
    assert {entry["title"] for entry in manifest["books"]} == {
        "Bells in the Low Field",
        "The Lantern Archive",
    }
    assert all(entry["processed_filename"].startswith("processed/") for entry in manifest["books"])
    assert {
        path.name: sha256_file(path) for path in (corpus / "raw").glob("*.epub")
    } == raw_hashes


def test_reprocessing_skips_unchanged_sources(tmp_path: Path) -> None:
    corpus = _prepare_corpus(tmp_path / "corpus")
    first = process_corpus(corpus, processed_at_utc="2026-01-01T00:00:00Z")
    second = process_corpus(corpus, processed_at_utc="2026-01-02T00:00:00Z")

    assert first["processed_count"] == 2
    assert second["processed_count"] == 0
    assert second["skipped_count"] == 2


def test_unreadable_processed_file_requires_force(tmp_path: Path) -> None:
    corpus = _prepare_corpus(tmp_path / "corpus")
    process_corpus(corpus, processed_at_utc="2026-01-01T00:00:00Z")
    processed = next((corpus / "processed").glob("*.json"))
    processed.write_text("{not json", encoding="utf-8")

    refused = process_corpus(corpus, processed_at_utc="2026-01-02T00:00:00Z")
    assert refused["failed_count"] == 1
    assert any("unreadable" in outcome.get("error", "") for outcome in refused["outcomes"])

    forced = process_corpus(
        corpus, force=True, processed_at_utc="2026-01-03T00:00:00Z"
    )
    assert forced["processed_count"] == 2
    assert json.loads(processed.read_text(encoding="utf-8"))["schema_version"] == 1


def test_validation_and_statistics_reports_are_written(tmp_path: Path) -> None:
    corpus = _prepare_corpus(tmp_path / "corpus")
    process_corpus(corpus, processed_at_utc="2026-01-01T00:00:00Z")

    validation = run_validation(corpus, validated_at_utc="2026-01-02T00:00:00Z")
    assert validation["status"] in ("ok", "warning")
    assert validation["book_count"] == 2
    assert all(book["source_hash_matches"] for book in validation["books"])
    assert all(book["manifest_consistent"] for book in validation["books"])
    validation_path = write_report(corpus, VALIDATION_REPORT_FILENAME, validation)
    assert validation_path.is_file()

    statistics = run_statistics(corpus, generated_at_utc="2026-01-02T00:00:00Z")
    assert statistics["statistics"]["book_count"] == 2
    statistics_path = write_report(corpus, STATISTICS_REPORT_FILENAME, statistics)
    assert statistics_path.is_file()


def test_validation_detects_source_hash_mismatch(tmp_path: Path) -> None:
    corpus = _prepare_corpus(tmp_path / "corpus")
    process_corpus(corpus, processed_at_utc="2026-01-01T00:00:00Z")
    raw = corpus / "raw" / "lantern.epub"
    replacement = tmp_path / "replacement.epub"
    shutil.copyfile(raw, replacement)
    replacement.write_bytes(replacement.read_bytes() + b"\n")
    shutil.move(str(replacement), raw)

    validation = run_validation(corpus)

    assert validation["status"] == "error"
    assert any(
        issue["code"] == "source_hash_mismatch"
        for book in validation["books"]
        for issue in book["issues"]
    )
