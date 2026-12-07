"""Tests for dataset artifact integrity, reloadability, and validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from novellm.corpus.io import sha256_file
from novellm.dataset import (
    DATASET_FORMAT_NAME,
    MANIFEST_FILENAME,
    RECORDS_FILENAME,
    TOKENS_FILENAME,
    DatasetError,
    load_prepared_dataset,
    prepare_and_save_dataset,
    prepare_dataset,
    save_prepared_dataset,
    validate_prepared_dataset,
)


def _prepare(
    corpus: Path,
    tokenizer: Path,
    directory: Path,
    *,
    context_length: int = 16,
):
    return prepare_and_save_dataset(
        corpus,
        tokenizer,
        directory,
        context_length=context_length,
    )


def _resign(manifest: dict) -> dict:
    unsigned = {key: value for key, value in manifest.items() if key != "integrity"}
    digest = hashlib.sha256(
        json.dumps(
            unsigned,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    manifest["integrity"] = {"algorithm": "sha256", "digest": digest}
    return manifest


def _write_manifest(path: Path, manifest: dict) -> None:
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def test_chapter_packed_dataset_uses_format_version_two(
    synthetic_corpus: Path,
    synthetic_tokenizer_path: Path,
    tmp_path: Path,
) -> None:
    directory = tmp_path / "chapter-dataset"
    dataset = prepare_dataset(
        synthetic_corpus,
        synthetic_tokenizer_path,
        context_length=16,
        packing_scope="chapter",
    )
    save_prepared_dataset(
        dataset, directory, created_at_utc="2026-01-01T00:00:00Z"
    )
    manifest = json.loads(
        (directory / MANIFEST_FILENAME).read_text(encoding="utf-8")
    )
    assert manifest["format_version"] == 2
    assert manifest["sequence_preparation"]["packing_scope"] == "chapter"
    assert manifest["sequence_preparation"]["special_tokens_in_stored_sequences"] == [
        "<|sep|>"
    ]
    reloaded = load_prepared_dataset(directory)
    assert reloaded.config.packing_scope == "chapter"
    assert reloaded.train.sequence_count == dataset.train.sequence_count


def test_prepare_save_and_reload_round_trip(
    synthetic_corpus: Path,
    synthetic_tokenizer_path: Path,
    tmp_path: Path,
) -> None:
    directory = tmp_path / "dataset"
    dataset, manifest_path = _prepare(
        synthetic_corpus, synthetic_tokenizer_path, directory
    )
    assert manifest_path == directory / MANIFEST_FILENAME
    assert (directory / "train" / TOKENS_FILENAME).is_file()
    assert (directory / "train" / RECORDS_FILENAME).is_file()
    assert (directory / "validation" / TOKENS_FILENAME).is_file()
    assert (directory / "validation" / RECORDS_FILENAME).is_file()
    assert not list(directory.rglob("*.tmp"))

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["format"] == DATASET_FORMAT_NAME
    assert manifest["format_version"] == 1
    assert manifest["tokenizer"]["sha256"] == sha256_file(synthetic_tokenizer_path)
    assert manifest["sequence_preparation"]["context_length"] == 16
    assert manifest["sequence_preparation"]["pad_token_id"] == 256
    assert manifest["splits"]["train"]["sequence_count"] == dataset.train.sequence_count

    reloaded = load_prepared_dataset(directory)
    assert reloaded.config == dataset.config
    assert reloaded.tokenizer == dataset.tokenizer
    assert reloaded.corpus == dataset.corpus
    assert reloaded.statistics == dataset.statistics
    assert reloaded.manifest is not None
    for name in ("train", "validation"):
        left = dataset.split(name)
        right = reloaded.split(name)
        assert [
            (sequence.sequence_id, sequence.tokens, sequence.paragraph_id)
            for sequence in left.sequences
        ] == [
            (sequence.sequence_id, sequence.tokens, sequence.paragraph_id)
            for sequence in right.sequences
        ]


def test_save_refuses_to_silently_replace_an_existing_dataset(
    synthetic_corpus: Path,
    synthetic_tokenizer_path: Path,
    tmp_path: Path,
) -> None:
    directory = tmp_path / "dataset"
    dataset = prepare_dataset(
        synthetic_corpus, synthetic_tokenizer_path, context_length=16
    )
    save_prepared_dataset(dataset, directory, created_at_utc="2026-01-01T00:00:00Z")
    with pytest.raises(DatasetError, match="not empty"):
        save_prepared_dataset(
            dataset, directory, created_at_utc="2026-01-02T00:00:00Z"
        )
    save_prepared_dataset(
        dataset,
        directory,
        overwrite=True,
        created_at_utc="2026-01-03T00:00:00Z",
    )
    manifest = json.loads(
        (directory / MANIFEST_FILENAME).read_text(encoding="utf-8")
    )
    assert manifest["created_at_utc"] == "2026-01-03T00:00:00Z"


def test_dataset_id_is_reproducible_for_the_same_inputs(
    synthetic_corpus: Path,
    synthetic_tokenizer_path: Path,
    tmp_path: Path,
) -> None:
    dataset = prepare_dataset(
        synthetic_corpus, synthetic_tokenizer_path, context_length=16
    )
    first = save_prepared_dataset(
        dataset, tmp_path / "first", created_at_utc="2026-01-01T00:00:00Z"
    )
    second = save_prepared_dataset(
        dataset, tmp_path / "second", created_at_utc="2026-01-02T00:00:00Z"
    )
    left = json.loads(first.read_text(encoding="utf-8"))
    right = json.loads(second.read_text(encoding="utf-8"))
    assert left["dataset_id"] == right["dataset_id"]
    assert left["created_at_utc"] != right["created_at_utc"]


def test_missing_manifest_has_an_actionable_error(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="prepare-dataset"):
        load_prepared_dataset(tmp_path / "missing")


def test_corrupted_token_and_record_files_are_rejected(
    synthetic_corpus: Path,
    synthetic_tokenizer_path: Path,
    tmp_path: Path,
) -> None:
    directory = tmp_path / "dataset"
    _prepare(synthetic_corpus, synthetic_tokenizer_path, directory)

    tokens_path = directory / "train" / TOKENS_FILENAME
    payload = bytearray(tokens_path.read_bytes())
    payload[0] ^= 0xFF
    tokens_path.write_bytes(bytes(payload))
    with pytest.raises(DatasetError, match="hash mismatch"):
        load_prepared_dataset(directory)

    # Restore the token file from a fresh save, then damage a record file.
    clean = tmp_path / "clean"
    dataset = prepare_dataset(
        synthetic_corpus, synthetic_tokenizer_path, context_length=16
    )
    save_prepared_dataset(dataset, clean, created_at_utc="2026-01-01T00:00:00Z")
    records_path = clean / "train" / RECORDS_FILENAME
    records_path.write_text("{not a record\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="hash mismatch"):
        load_prepared_dataset(clean)


def test_manifest_tampering_and_unsupported_versions_are_rejected(
    synthetic_corpus: Path,
    synthetic_tokenizer_path: Path,
    tmp_path: Path,
) -> None:
    directory = tmp_path / "dataset"
    _prepare(synthetic_corpus, synthetic_tokenizer_path, directory)
    manifest_path = directory / MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    manifest["statistics"]["train_tokens"] += 1
    _write_manifest(manifest_path, manifest)
    with pytest.raises(DatasetError, match="integrity"):
        load_prepared_dataset(directory)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["format_version"] = 999
    _write_manifest(manifest_path, manifest)
    with pytest.raises(DatasetError, match="format version"):
        load_prepared_dataset(directory)


def test_structurally_invalid_records_are_rejected_even_with_recomputed_hashes(
    synthetic_corpus: Path,
    synthetic_tokenizer_path: Path,
    tmp_path: Path,
) -> None:
    directory = tmp_path / "dataset"
    _prepare(synthetic_corpus, synthetic_tokenizer_path, directory)
    manifest_path = directory / MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    records_path = directory / "train" / RECORDS_FILENAME
    lines = records_path.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[0])
    record["sequence_id"] = 99
    lines[0] = json.dumps(record, sort_keys=True)
    records_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest["splits"]["train"]["records_sha256"] = sha256_file(records_path)
    _write_manifest(manifest_path, _resign(manifest))
    with pytest.raises(DatasetError, match="sequence_id"):
        load_prepared_dataset(directory)


def test_incomplete_paragraph_windows_are_rejected_with_recomputed_hashes(
    synthetic_corpus: Path,
    synthetic_tokenizer_path: Path,
    tmp_path: Path,
) -> None:
    directory = tmp_path / "dataset"
    _prepare(synthetic_corpus, synthetic_tokenizer_path, directory)
    manifest_path = directory / MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    records_path = directory / "train" / RECORDS_FILENAME
    lines = records_path.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[0])
    record["window_count"] = record["window_count"] + 1
    lines[0] = json.dumps(record, sort_keys=True)
    records_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest["splits"]["train"]["records_sha256"] = sha256_file(records_path)
    _write_manifest(manifest_path, _resign(manifest))
    with pytest.raises(DatasetError, match="incomplete or duplicate windows"):
        load_prepared_dataset(directory)


def test_special_token_ids_in_stored_text_are_rejected(
    synthetic_corpus: Path,
    synthetic_tokenizer_path: Path,
    tmp_path: Path,
) -> None:
    directory = tmp_path / "dataset"
    _prepare(synthetic_corpus, synthetic_tokenizer_path, directory)
    manifest_path = directory / MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    tokens_path = directory / "train" / TOKENS_FILENAME
    payload = bytearray(tokens_path.read_bytes())
    payload[0:4] = (256).to_bytes(4, "little")
    tokens_path.write_bytes(bytes(payload))
    manifest["splits"]["train"]["tokens_sha256"] = sha256_file(tokens_path)
    _write_manifest(manifest_path, _resign(manifest))
    with pytest.raises(DatasetError, match="special-token ID"):
        load_prepared_dataset(directory)


def test_tokenizer_hash_must_match_the_recorded_artifact(
    synthetic_corpus: Path,
    synthetic_tokenizer_path: Path,
    tmp_path: Path,
) -> None:
    directory = tmp_path / "dataset"
    _prepare(synthetic_corpus, synthetic_tokenizer_path, directory)
    replacement = tmp_path / "replacement-tokenizer.json"
    replacement.write_bytes(synthetic_tokenizer_path.read_bytes() + b"\n")
    with pytest.raises(DatasetError, match="Tokenizer hash mismatch"):
        load_prepared_dataset(directory, tokenizer_path=replacement)


def test_validation_passes_for_consistent_artifacts_and_fails_when_tampered(
    synthetic_corpus: Path,
    synthetic_tokenizer_path: Path,
    tmp_path: Path,
) -> None:
    directory = tmp_path / "dataset"
    dataset, _ = _prepare(
        synthetic_corpus, synthetic_tokenizer_path, directory
    )
    report = validate_prepared_dataset(
        dataset,
        corpus_dir=synthetic_corpus,
        tokenizer_path=synthetic_tokenizer_path,
    )
    assert report["status"] == "ok"
    assert report["errors"] == []
    assert report["check_count"] >= 8

    wrong_tokenizer = tmp_path / "wrong-tokenizer.json"
    wrong_tokenizer.write_bytes(synthetic_tokenizer_path.read_bytes() + b"\n")
    report = validate_prepared_dataset(dataset, tokenizer_path=wrong_tokenizer)
    assert report["status"] == "error"
    assert any("Tokenizer hash mismatch" in error for error in report["errors"])

    wrong_corpus = tmp_path / "wrong-corpus"
    wrong_corpus.mkdir()
    report = validate_prepared_dataset(dataset, corpus_dir=wrong_corpus)
    assert report["status"] == "error"
    assert report["errors"]

    dataset.statistics["train_tokens"] = dataset.statistics["train_tokens"] + 1
    report = validate_prepared_dataset(dataset, tokenizer_path=synthetic_tokenizer_path)
    assert report["status"] == "error"
    assert any("statistics" in error for error in report["errors"])
