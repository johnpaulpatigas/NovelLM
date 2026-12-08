"""Tests for M3.1 tensor batch caches."""

from __future__ import annotations

import pytest
import torch

from novellm.dataset.batching import dataset_batches, iter_batches
from novellm.dataset.tensor_cache import (
    build_split_tensor_cache,
    iter_tensor_batches,
)
from tests.fixtures.training_factory import make_tiny_dataset


@pytest.fixture
def prepared_dataset():
    return make_tiny_dataset()


def test_tensor_batches_match_tuple_batches(prepared_dataset) -> None:
    split = prepared_dataset.train
    cache = build_split_tensor_cache(
        split,
        pad_token_id=prepared_dataset.pad_token_id,
        context_length=prepared_dataset.config.context_length,
    )
    tuple_batches = list(
        iter_batches(
            split,
            batch_size=3,
            seed=17,
            epoch=2,
            pad_token_id=prepared_dataset.pad_token_id,
            context_length=prepared_dataset.config.context_length,
        )
    )
    tensor_batches = list(
        iter_tensor_batches(cache, batch_size=3, seed=17, epoch=2)
    )
    assert len(tuple_batches) == len(tensor_batches)
    for left, right in zip(tuple_batches, tensor_batches):
        assert left.sequence_ids == tuple(
            right.cache.sequence_ids.index_select(0, right.indices).tolist()
        )
        assert left.target_token_count == right.target_token_count
        tensors = right.to_torch("cpu")
        assert tensors["input_ids"].tolist() == [list(row) for row in left.input_ids]
        assert tensors["target_ids"].tolist() == [list(row) for row in left.target_ids]
        assert tensors["attention_mask"].tolist() == [
            list(row) for row in left.attention_mask
        ]
        assert tensors["loss_mask"].tolist() == [list(row) for row in left.loss_mask]


def test_tensor_batch_mps_transfer_when_available(prepared_dataset) -> None:
    if not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    cache = build_split_tensor_cache(
        prepared_dataset.train,
        pad_token_id=prepared_dataset.pad_token_id,
        context_length=prepared_dataset.config.context_length,
    )
    batch = next(iter_tensor_batches(cache, batch_size=2, seed=17, epoch=0))
    tensors = batch.to_torch("mps")
    assert tensors["input_ids"].device.type == "mps"


def test_recommend_mps_batching_divisors() -> None:
    from novellm.training.mps_profile import recommend_mps_training_batching

    settings = recommend_mps_training_batching(
        probed_micro_batch=128, effective_batch_target=112
    )
    assert settings["batch_size"] >= 1
    assert settings["gradient_accumulation_steps"] >= 1
    assert (
        settings["batch_size"] * settings["gradient_accumulation_steps"]
        == settings["effective_batch_size"]
    )