"""Tests for deterministic causal batching, padding masks, and shuffle order."""

from __future__ import annotations

from typing import List, Tuple

import pytest

from novellm.dataset import (
    DatasetError,
    DatasetSplit,
    TokenSequence,
    TokenBatch,
    batch_count,
    deterministic_order,
    iter_batches,
    prepare_dataset,
)
from novellm.tokenizer import PAD_TOKEN, load_tokenizer


def _sequence(
    sequence_id: int,
    tokens: Tuple[int, ...],
    *,
    book_id: str = "book-a",
    chapter_index: int = 0,
    paragraph_index: int = 0,
    window_index: int = 0,
    window_count: int = 1,
) -> TokenSequence:
    return TokenSequence(
        sequence_id=sequence_id,
        tokens=tokens,
        book_id=book_id,
        book_title="Synthetic Book",
        chapter_index=chapter_index,
        chapter_id="chapter-{}".format(chapter_index),
        chapter_title="Synthetic Chapter",
        paragraph_index=paragraph_index,
        paragraph_id="p-{}".format(paragraph_index),
        kind="paragraph",
        original_text_length=10,
        raw_text_length=10,
        paragraph_token_count=len(tokens),
        window_index=window_index,
        window_count=window_count,
        tokenizer_id="test-tokenizer",
        tokenizer_version="2",
    )


def _split(sequences: List[TokenSequence], name: str = "train") -> DatasetSplit:
    return DatasetSplit(name=name, sequences=tuple(sequences))


def test_full_windows_need_no_padding() -> None:
    split = _split([_sequence(index, (10, 11, 12, 13, 14)) for index in range(3)])
    batch = next(
        iter_batches(
            split,
            batch_size=3,
            context_length=4,
            pad_token_id=999,
            shuffle=False,
        )
    )
    assert isinstance(batch, TokenBatch)
    assert batch.width == 4
    assert not batch.padded
    assert batch.padding_token_count == 0
    assert batch.real_token_count == 12
    assert batch.attention_mask == ((1, 1, 1, 1), (1, 1, 1, 1), (1, 1, 1, 1))
    assert batch.loss_mask == batch.attention_mask
    for row in batch.input_ids:
        assert row == (10, 11, 12, 13)
    for row in batch.target_ids:
        assert row == (11, 12, 13, 14)


def test_short_sequences_are_right_padded_and_masked() -> None:
    split = _split(
        [
            _sequence(0, (10, 11, 12)),
            _sequence(1, (20, 21, 22, 23, 24)),
        ]
    )
    batch = next(
        iter_batches(
            split,
            batch_size=2,
            context_length=4,
            pad_token_id=999,
            shuffle=False,
        )
    )
    assert batch.width == 4
    assert batch.padded
    assert batch.input_ids == ((10, 11, 999, 999), (20, 21, 22, 23))
    assert batch.target_ids == ((11, 12, 999, 999), (21, 22, 23, 24))
    assert batch.attention_mask == ((1, 1, 0, 0), (1, 1, 1, 1))
    assert batch.loss_mask == ((1, 1, 0, 0), (1, 1, 1, 1))
    assert batch.real_token_count == 6
    assert batch.target_token_count == 6
    assert batch.padding_token_count == 2


def test_incomplete_final_batch_is_retained_or_dropped() -> None:
    split = _split(
        [_sequence(index, (index, index + 1, index + 2)) for index in range(5)]
    )
    retained = list(
        iter_batches(
            split,
            batch_size=2,
            context_length=4,
            pad_token_id=999,
            shuffle=False,
        )
    )
    assert [batch.batch_size for batch in retained] == [2, 2, 1]
    assert [batch.batch_index for batch in retained] == [0, 1, 2]

    dropped = list(
        iter_batches(
            split,
            batch_size=2,
            context_length=4,
            pad_token_id=999,
            shuffle=False,
            drop_last=True,
        )
    )
    assert [batch.batch_size for batch in dropped] == [2, 2]
    assert batch_count(5, 2) == 3
    assert batch_count(5, 2, drop_last=True) == 2
    assert batch_count(0, 2) == 0


def test_targets_are_exactly_inputs_shifted_by_one() -> None:
    sequences = [
        _sequence(0, (1, 2, 3)),
        _sequence(1, (4, 5, 6, 7, 8)),
        _sequence(2, (9, 10, 11, 12, 13)),
    ]
    by_id = {sequence.sequence_id: sequence for sequence in sequences}
    batch = next(
        iter_batches(
            _split(sequences),
            batch_size=3,
            context_length=4,
            pad_token_id=999,
            shuffle=False,
        )
    )
    for row_index, sequence_id in enumerate(batch.sequence_ids):
        tokens = by_id[sequence_id].tokens
        for position in range(batch.width):
            if position < len(tokens) - 1:
                assert batch.input_ids[row_index][position] == tokens[position]
                assert batch.target_ids[row_index][position] == tokens[position + 1]
                assert batch.attention_mask[row_index][position] == 1
                assert batch.loss_mask[row_index][position] == 1
            else:
                assert batch.input_ids[row_index][position] == 999
                assert batch.target_ids[row_index][position] == 999
                assert batch.attention_mask[row_index][position] == 0
                assert batch.loss_mask[row_index][position] == 0


def test_batch_provenance_matches_the_selected_sequences() -> None:
    sequences = [
        _sequence(
            index,
            (index, index + 1, index + 2),
            book_id="book-{}".format(index % 2),
            chapter_index=index % 3,
            paragraph_index=index,
        )
        for index in range(6)
    ]
    batch = next(
        iter_batches(
            _split(sequences),
            batch_size=4,
            context_length=4,
            pad_token_id=999,
            shuffle=False,
        )
    )
    selected = sequences[:4]
    assert batch.sequence_ids == tuple(item.sequence_id for item in selected)
    assert batch.book_ids == tuple(item.book_id for item in selected)
    assert batch.chapter_keys == tuple(item.chapter_key for item in selected)
    assert batch.paragraph_keys == tuple(
        (item.book_id, item.chapter_index, item.paragraph_index)
        for item in selected
    )


def test_shuffle_is_deterministic_and_epoch_dependent() -> None:
    split = _split([_sequence(index, (index, index + 1)) for index in range(20)])
    first = list(
        iter_batches(
            split,
            batch_size=4,
            context_length=4,
            pad_token_id=999,
            seed=7,
            epoch=0,
        )
    )
    second = list(
        iter_batches(
            split,
            batch_size=4,
            context_length=4,
            pad_token_id=999,
            seed=7,
            epoch=0,
        )
    )
    assert [batch.sequence_ids for batch in first] == [
        batch.sequence_ids for batch in second
    ]
    other_seed = list(
        iter_batches(
            split,
            batch_size=4,
            context_length=4,
            pad_token_id=999,
            seed=8,
            epoch=0,
        )
    )
    assert [batch.sequence_ids for batch in first] != [
        batch.sequence_ids for batch in other_seed
    ]
    other_epoch = list(
        iter_batches(
            split,
            batch_size=4,
            context_length=4,
            pad_token_id=999,
            seed=7,
            epoch=1,
        )
    )
    assert [batch.sequence_ids for batch in first] != [
        batch.sequence_ids for batch in other_epoch
    ]

    unordered = list(
        iter_batches(
            split,
            batch_size=5,
            context_length=4,
            pad_token_id=999,
            shuffle=False,
        )
    )
    assert [batch.sequence_ids for batch in unordered] == [
        tuple(range(0, 5)),
        tuple(range(5, 10)),
        tuple(range(10, 15)),
        tuple(range(15, 20)),
    ]
    assert deterministic_order(20, seed=7, epoch=0) == deterministic_order(
        20, seed=7, epoch=0
    )


def test_batching_rejects_invalid_configuration_and_oversized_sequences() -> None:
    split = _split([_sequence(0, (1, 2, 3))])
    with pytest.raises(ValueError, match="batch_size"):
        list(iter_batches(split, batch_size=0, pad_token_id=999))
    with pytest.raises(ValueError, match="pad_token_id"):
        list(iter_batches(split, batch_size=1))
    oversized = _split([_sequence(0, (1, 2, 3, 4, 5))])
    with pytest.raises(DatasetError, match="exceeds the configured window"):
        list(
            iter_batches(
                oversized,
                batch_size=1,
                context_length=3,
                pad_token_id=999,
            )
        )


def test_batches_can_be_converted_to_cpu_and_optional_mps_tensors() -> None:
    import torch

    split = _split([_sequence(0, (1, 2, 3)), _sequence(1, (4, 5, 6, 7, 8))])
    batch = next(
        iter_batches(
            split,
            batch_size=2,
            context_length=4,
            pad_token_id=999,
            shuffle=False,
        )
    )
    tensors = batch.to_torch()
    assert tensors["input_ids"].shape == (2, 4)
    assert tensors["input_ids"].dtype == torch.long
    assert tensors["input_ids"].device.type == "cpu"
    assert tensors["loss_mask"].tolist() == [[1, 1, 0, 0], [1, 1, 1, 1]]

    if torch.backends.mps.is_available():  # pragma: no cover - host dependent
        mps = batch.to_torch("mps")
        assert mps["input_ids"].device.type == "mps"


def test_prepared_dataset_batches_use_its_tokenizer_and_context(
    synthetic_corpus, synthetic_tokenizer_path
) -> None:
    from novellm.dataset import dataset_batches

    dataset = prepare_dataset(
        synthetic_corpus, synthetic_tokenizer_path, context_length=16
    )
    tokenizer = load_tokenizer(synthetic_tokenizer_path)
    assert tokenizer.encode_special(PAD_TOKEN)[0] == dataset.pad_token_id
    first = next(dataset_batches(dataset, "train", batch_size=4, seed=17))
    assert first.width <= 16
    assert first.split == "train"
    assert len(first.input_ids) == first.batch_size
    for row in first.input_ids:
        assert len(row) == first.width
