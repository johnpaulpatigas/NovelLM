"""Shared fixtures for deterministic M3.1 dataset tests."""

from pathlib import Path

import pytest

from tests.fixtures.dataset_factory import (
    build_synthetic_bpe_2048,
    build_synthetic_corpus,
)


@pytest.fixture(scope="session")
def synthetic_tokenizer_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build one small 2048-vocabulary BPE artifact for the whole test session."""
    root = tmp_path_factory.mktemp("synthetic-tokenizer")
    return build_synthetic_bpe_2048(root / "bpe-2048.json")


@pytest.fixture(scope="session")
def synthetic_tokenizer_4096_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build one 4096-vocabulary BPE artifact for regression tests."""
    root = tmp_path_factory.mktemp("synthetic-tokenizer-4096")
    return build_synthetic_bpe_2048(
        root / "bpe-4096.json", target_vocab_size=4096
    )


@pytest.fixture
def synthetic_corpus(tmp_path: Path) -> Path:
    """Return a two-book, six-chapter original synthetic processed corpus."""
    return build_synthetic_corpus(tmp_path / "corpus")
