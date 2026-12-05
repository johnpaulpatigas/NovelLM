"""Tests for the prepare-dataset, inspect-dataset, and validate-dataset CLI."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from novellm.__main__ import main
from novellm.dataset import MANIFEST_FILENAME


def _run(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> int:
    monkeypatch.setattr(sys, "argv", ["novellm", *arguments])
    return main()


def test_dataset_cli_lifecycle(
    synthetic_corpus: Path,
    synthetic_tokenizer_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    dataset_dir = tmp_path / "artifacts" / "bpe-2048"
    common = (
        "--corpus-dir",
        str(synthetic_corpus),
        "--tokenizer",
        str(synthetic_tokenizer_path),
        "--dataset-dir",
        str(dataset_dir),
    )

    assert (
        _run(
            monkeypatch,
            "prepare-dataset",
            *common,
            "--context-length",
            "16",
        )
        == 0
    )
    prepared = capsys.readouterr().out
    assert "Format: novellm-token-dataset v1" in prepared
    assert "Tokens: total" in prepared
    assert "Sequences: train" in prepared
    assert "Manifest: {}".format(dataset_dir / MANIFEST_FILENAME) in prepared
    assert "The bell rang once." not in prepared
    assert (dataset_dir / MANIFEST_FILENAME).is_file()

    assert _run(monkeypatch, "inspect-dataset", *common) == 0
    inspected = capsys.readouterr().out
    assert "Tokenizer: {}".format(synthetic_tokenizer_path.stem) in inspected
    assert "Split: chapter" in inspected
    assert "The bell rang once." not in inspected

    assert (
        _run(monkeypatch, "validate-dataset", *common)
        == 0
    )
    validated = capsys.readouterr().out
    assert "[OK] chapter_leakage" in validated
    assert "[OK] tokenizer_hash" in validated
    assert "Status: OK" in validated

    wrong_corpus = tmp_path / "wrong-corpus"
    wrong_corpus.mkdir()
    assert (
        _run(
            monkeypatch,
            "validate-dataset",
            "--corpus-dir",
            str(wrong_corpus),
            "--tokenizer",
            str(synthetic_tokenizer_path),
            "--dataset-dir",
            str(dataset_dir),
        )
        == 1
    )
    failed = capsys.readouterr().out
    assert "Status: ERROR" in failed
    assert "corpus_source" in failed


def test_prepare_dataset_refuses_existing_artifacts_without_overwrite(
    synthetic_corpus: Path,
    synthetic_tokenizer_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_dir = tmp_path / "artifacts"
    arguments = (
        "prepare-dataset",
        "--corpus-dir",
        str(synthetic_corpus),
        "--tokenizer",
        str(synthetic_tokenizer_path),
        "--dataset-dir",
        str(dataset_dir),
        "--context-length",
        "16",
    )
    assert _run(monkeypatch, *arguments) == 0
    with pytest.raises(SystemExit):
        _run(monkeypatch, *arguments)
    assert _run(monkeypatch, *arguments, "--overwrite") == 0


def test_prepare_dataset_uses_the_external_default_dataset_directory(
    synthetic_corpus: Path,
    synthetic_tokenizer_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer_path = synthetic_corpus / "tokenizers" / "bpe-2048.json"
    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer_path.write_bytes(synthetic_tokenizer_path.read_bytes())
    assert (
        _run(
            monkeypatch,
            "prepare-dataset",
            "--corpus-dir",
            str(synthetic_corpus),
            "--context-length",
            "16",
        )
        == 0
    )
    assert (synthetic_corpus / "datasets" / "bpe-2048" / MANIFEST_FILENAME).is_file()


def test_validate_dataset_can_skip_the_source_corpus(
    synthetic_corpus: Path,
    synthetic_tokenizer_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    dataset_dir = tmp_path / "artifacts"
    assert (
        _run(
            monkeypatch,
            "prepare-dataset",
            "--corpus-dir",
            str(synthetic_corpus),
            "--tokenizer",
            str(synthetic_tokenizer_path),
            "--dataset-dir",
            str(dataset_dir),
            "--context-length",
            "16",
        )
        == 0
    )
    capsys.readouterr()
    assert (
        _run(
            monkeypatch,
            "validate-dataset",
            "--dataset-dir",
            str(dataset_dir),
            "--tokenizer",
            str(synthetic_tokenizer_path),
            "--skip-corpus",
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "corpus_source" not in output
    assert "Status: OK" in output
