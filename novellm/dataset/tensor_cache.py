"""CPU tensor caches for fixed-width causal batches on prepared datasets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Sequence, Tuple

import torch
from torch import Tensor

from novellm.dataset.batching import (
    DEFAULT_SEED,
    _validate_batch_size,
    _validate_epoch,
    batch_count,
    deterministic_order,
)
from novellm.dataset.dataset import DatasetSplit


@dataclass(frozen=True)
class SplitTensorCache:
    """Pre-padded per-sequence tensors for fast indexed batching."""

    split: str
    pad_token_id: int
    context_length: int
    input_ids: Tensor
    target_ids: Tensor
    attention_mask: Tensor
    loss_mask: Tensor
    target_token_counts: Tensor
    sequence_ids: Tensor

    @property
    def sequence_count(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def width(self) -> int:
        return int(self.input_ids.shape[1])


@dataclass(frozen=True)
class TensorBatch:
    """One training batch backed by :class:`SplitTensorCache` indices."""

    split: str
    batch_index: int
    epoch: int
    cache: SplitTensorCache
    indices: Tensor

    @property
    def batch_size(self) -> int:
        return int(self.indices.shape[0])

    @property
    def width(self) -> int:
        mask = self.cache.attention_mask.index_select(0, self.indices)
        return int(mask.sum(dim=1).max().item())

    @property
    def target_token_count(self) -> int:
        return int(self.cache.target_token_counts.index_select(0, self.indices).sum().item())

    def to_torch(self, device: str = "cpu") -> dict:
        import torch as torch_module

        if not isinstance(device, str) or not device:
            raise ValueError("device must be a non-empty string.")
        target_device = torch_module.device(device)
        non_blocking = target_device.type == "cuda"
        index = self.indices
        width = self.width
        return {
            "input_ids": self.cache.input_ids.index_select(0, index)[:, :width].to(
                target_device, non_blocking=non_blocking
            ),
            "target_ids": self.cache.target_ids.index_select(0, index)[:, :width].to(
                target_device, non_blocking=non_blocking
            ),
            "attention_mask": self.cache.attention_mask.index_select(0, index)[
                :, :width
            ].to(target_device, non_blocking=non_blocking),
            "loss_mask": self.cache.loss_mask.index_select(0, index)[:, :width].to(
                target_device, non_blocking=non_blocking
            ),
            "sequence_ids": self.cache.sequence_ids.index_select(0, index).to(
                target_device, non_blocking=non_blocking
            ),
        }


def build_split_tensor_cache(
    split: DatasetSplit,
    *,
    pad_token_id: int,
    context_length: int,
) -> SplitTensorCache:
    """Materialize padded causal tensors for every sequence in ``split``."""
    if not isinstance(split, DatasetSplit):
        raise TypeError("split must be a DatasetSplit.")
    if not split.sequences:
        raise ValueError("Cannot build a tensor cache from an empty split.")
    if not isinstance(pad_token_id, int) or isinstance(pad_token_id, bool) or pad_token_id < 0:
        raise ValueError("pad_token_id must be a non-negative integer.")
    if (
        not isinstance(context_length, int)
        or isinstance(context_length, bool)
        or context_length < 1
    ):
        raise ValueError("context_length must be a positive integer.")

    count = len(split.sequences)
    input_rows: List[List[int]] = []
    target_rows: List[List[int]] = []
    attention_rows: List[List[int]] = []
    loss_rows: List[List[int]] = []
    sequence_ids: List[int] = []
    for sequence in split.sequences:
        tokens = tuple(int(token_id) for token_id in sequence.tokens)
        if len(tokens) < 2:
            raise ValueError(
                "{} sequence {} has {} token(s); causal batching requires at least 2.".format(
                    split.name, sequence.sequence_id, len(tokens)
                )
            )
        if len(tokens) > context_length + 1:
            raise ValueError(
                "{} sequence {} exceeds the configured context window.".format(
                    split.name, sequence.sequence_id
                )
            )
        inputs = list(tokens[:-1])
        targets = list(tokens[1:])
        width = len(inputs)
        padding = context_length - width
        input_rows.append(inputs + [pad_token_id] * padding)
        target_rows.append(targets + [pad_token_id] * padding)
        attention_rows.append([1] * width + [0] * padding)
        loss_rows.append([1] * len(targets) + [0] * padding)
        sequence_ids.append(int(sequence.sequence_id))

    return SplitTensorCache(
        split=split.name,
        pad_token_id=pad_token_id,
        context_length=context_length,
        input_ids=torch.tensor(input_rows, dtype=torch.long),
        target_ids=torch.tensor(target_rows, dtype=torch.long),
        attention_mask=torch.tensor(attention_rows, dtype=torch.long),
        loss_mask=torch.tensor(loss_rows, dtype=torch.long),
        target_token_counts=torch.tensor(
            [sum(row) for row in loss_rows], dtype=torch.long
        ),
        sequence_ids=torch.tensor(sequence_ids, dtype=torch.long),
    )


def iter_tensor_batches(
    cache: SplitTensorCache,
    *,
    batch_size: int = 8,
    seed: int = DEFAULT_SEED,
    epoch: int = 0,
    shuffle: bool = True,
    drop_last: bool = False,
) -> Iterator[TensorBatch]:
    """Yield tensor batches in the same order as :func:`iter_batches`."""
    size = _validate_batch_size(batch_size)
    epoch = _validate_epoch(epoch)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer.")
    count = cache.sequence_count
    if count == 0:
        return

    order = (
        deterministic_order(count, seed, epoch)
        if shuffle
        else tuple(range(count))
    )
    position = 0
    index = 0
    while position < len(order):
        chunk = order[position : position + size]
        position += size
        if drop_last and len(chunk) < size:
            break
        indices = torch.tensor(chunk, dtype=torch.long)
        yield TensorBatch(
            split=cache.split,
            batch_index=index,
            epoch=epoch,
            cache=cache,
            indices=indices,
        )
        index += 1


def tensor_batch_count(
    cache: SplitTensorCache, batch_size: int, *, drop_last: bool = False
) -> int:
    return batch_count(cache.sequence_count, batch_size, drop_last=drop_last)