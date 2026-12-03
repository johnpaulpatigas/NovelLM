"""Tests for the corpus CLI commands and exit codes."""

import sys
from pathlib import Path

import pytest

from novellm.__main__ import main
from tests.fixtures.epub_factory import build_epub2


def _run(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> int:
    monkeypatch.setattr(sys, "argv", ["novellm", *arguments])
    return main()


def _corpus(tmp_path: Path) -> Path:
    raw = tmp_path / "corpus" / "raw"
    raw.mkdir(parents=True)
    build_epub2(raw / "lantern.epub")
    return tmp_path / "corpus"


def test_corpus_lifecycle_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    corpus = _corpus(tmp_path)

    assert _run(monkeypatch, "corpus", "inspect", "--corpus-dir", str(corpus)) == 0
    captured = capsys.readouterr()
    assert "Raw EPUB files: 1" in captured.out
    assert "The Lantern Archive" in captured.out

    assert _run(monkeypatch, "corpus", "extract", "--corpus-dir", str(corpus)) == 0
    captured = capsys.readouterr()
    assert "PROCESSED" in captured.out
    assert "4 chapters" in captured.out

    assert _run(monkeypatch, "corpus", "list", "--corpus-dir", str(corpus)) == 0
    captured = capsys.readouterr()
    assert "Books: 1" in captured.out
    assert "The Lantern Archive" in captured.out

    assert _run(monkeypatch, "corpus", "validate", "--corpus-dir", str(corpus)) == 0
    captured = capsys.readouterr()
    assert "Validation status:" in captured.out
    assert "Report:" in captured.out

    assert _run(monkeypatch, "corpus", "stats", "--corpus-dir", str(corpus)) == 0
    captured = capsys.readouterr()
    assert "Books: 1" in captured.out
    assert "Words:" in captured.out
    assert "Report:" in captured.out


def test_corpus_extract_reports_failures_with_nonzero_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    corpus = tmp_path / "corpus"
    raw = corpus / "raw"
    raw.mkdir(parents=True)
    (raw / "broken.epub").write_bytes(b"not a zip file")

    assert _run(monkeypatch, "corpus", "extract", "--corpus-dir", str(corpus)) == 1
    captured = capsys.readouterr()
    assert "FAILED" in captured.out
    assert "failed: 1" in captured.out


def test_corpus_inspect_rejects_missing_corpus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(SystemExit) as error:
        _run(
            monkeypatch,
            "corpus",
            "inspect",
            "--corpus-dir",
            str(tmp_path / "missing"),
        )
    assert error.value.code == 2
