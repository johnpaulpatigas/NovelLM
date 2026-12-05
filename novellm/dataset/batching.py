"""Deterministic causal language-model batching for prepared token datasets.

Batches are produced as plain Python tuples so that dataset preparation stays
CPU-only and framework-agnostic.  Each :class:`TokenBatch` can be converted to
PyTorch tensors on CPU or Apple Silicon MPS with :meth:`TokenBatch.to_torch`.

The causal contract is strict:

* ``input_ids`` are a sequence's tokens except the final token.
* ``target_ids`` are the same tokens shifted left by one position.
* Padding is right-aligned and never crosses a paragraph boundary because each
  sequence itself is one paragraph window.
* ``attention_mask`` marks real input positions and ``loss_mask`` marks real
  target positions.  Padding is represented by the tokenizer's reserved
  ``<|pad|>`` token and is always excluded from the loss.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from novellm.dataset.dataset import DatasetError, DatasetSplit, PreparedDataset, TokenSequence

DEFAULT_SEED = 17


@dataclass(frozen=True)
class TokenBatch:
    """One causal input/target batch with provenance and loss masks."""

    split: str
    batch_index: int
    epoch: int
    sequence_ids: Tuple[int, ...]
    book_ids: Tuple[str, ...]
    chapter_keys: Tuple[Tuple[str, int], ...]
    paragraph_keys: Tuple[Tuple[str, int, int], ...]
    input_ids: Tuple[Tuple[int, ...], ...]
    target_ids: Tuple[Tuple[int, ...], ...]
    attention_mask: Tuple[Tuple[int, ...], ...]
    loss_mask: Tuple[Tuple[int, ...], ...]
    pad_token_id: int
    context_length: int

    @property
    def batch_size(self) -> int:
        return len(self.sequence_ids)

    @property
    def width(self) -> int:
        """Return the padded sequence width of this batch."""
        return len(self.input_ids[0]) if self.input_ids else 0

    @property
    def padded(self) -> bool:
        return any(0 in row for row in self.attention_mask)

    @property
    def real_token_count(self) -> int:
        return sum(sum(row) for row in self.attention_mask)

    @property
    def padding_token_count(self) -> int:
        return self.batch_size * self.width - self.real_token_count

    @property
    def target_token_count(self) -> int:
        return sum(sum(row) for row in self.loss_mask)

    def to_torch(self, device: str = "cpu") -> Dict[str, Any]:
        """Convert the batch to PyTorch tensors on ``device``.

        PyTorch is imported lazily so preparing and inspecting a dataset never
        requires a GPU or an initialized device.
        """
        import torch

        if not isinstance(device, str) or not device:
            raise ValueError("device must be a non-empty string.")
        target_device = torch.device(device)
        return {
            "input_ids": torch.tensor(self.input_ids, dtype=torch.long, device=target_device),
            "target_ids": torch.tensor(self.target_ids, dtype=torch.long, device=target_device),
            "attention_mask": torch.tensor(
                self.attention_mask, dtype=torch.long, device=target_device
            ),
            "loss_mask": torch.tensor(self.loss_mask, dtype=torch.long, device=target_device),
            "sequence_ids": torch.tensor(
                self.sequence_ids, dtype=torch.long, device=target_device
            ),
        }


def _validate_batch_size(batch_size: int) -> int:
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    return batch_size


def _validate_epoch(epoch: int) -> int:
    if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0:
        raise ValueError("epoch must be a non-negative integer.")
    return epoch


def deterministic_order(count: int, seed: int, epoch: int = 0) -> Tuple[int, ...]:
    """Return a reproducible shuffled ordering of ``range(count)``.

    The ordering depends only on the split size, the seed, and the epoch.  A
    dedicated digest avoids Python's process-randomized ``hash`` and keeps the
    result stable across sessions and platforms.
    """
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError("count must be a non-negative integer.")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer.")
    epoch = _validate_epoch(epoch)
    indices = list(range(count))
    digest = hashlib.sha256(
        "novellm-dataset-batches:{}:{}".format(seed, epoch).encode("utf-8")
    ).digest()
    random.Random(int.from_bytes(digest[:16], "big")).shuffle(indices)
    return tuple(indices)


def batch_count(
    sequence_count: int, batch_size: int, *, drop_last: bool = False
) -> int:
    """Return the number of batches for one epoch."""
    if (
        not isinstance(sequence_count, int)
        or isinstance(sequence_count, bool)
        or sequence_count < 0
    ):
        raise ValueError("sequence_count must be a non-negative integer.")
    size = _validate_batch_size(batch_size)
    if sequence_count == 0:
        return 0
    if drop_last:
        return sequence_count // size
    return (sequence_count + size - 1) // size


def _batch_from_sequences(
    split: str,
    sequences: Sequence[TokenSequence],
    batch_index: int,
    epoch: int,
    pad_token_id: int,
    context_length: int,
) -> TokenBatch:
    if not sequences:
        raise DatasetError("Cannot build a batch from zero sequences.")
    if not isinstance(pad_token_id, int) or isinstance(pad_token_id, bool) or pad_token_id < 0:
        raise ValueError("pad_token_id must be a non-negative integer.")

    input_rows: List[Tuple[int, ...]] = []
    target_rows: List[Tuple[int, ...]] = []
    attention_rows: List[Tuple[int, ...]] = []
    loss_rows: List[Tuple[int, ...]] = []
    widths: List[int] = []
    for sequence in sequences:
        tokens = tuple(int(token_id) for token_id in sequence.tokens)
        if len(tokens) < 2:
            raise DatasetError(
                "{} sequence {} has {} token(s); causal batching requires at least 2.".format(
                    split, sequence.sequence_id, len(tokens)
                )
            )
        if len(tokens) > context_length + 1:
            raise DatasetError(
                "{} sequence {} has {} tokens, which exceeds the configured window of {}.".format(
                    split, sequence.sequence_id, len(tokens), context_length + 1
                )
            )
        inputs = tokens[:-1]
        targets = tokens[1:]
        input_rows.append(inputs)
        target_rows.append(targets)
        widths.append(len(inputs))

    width = max(widths)
    pad_inputs: List[Tuple[int, ...]] = []
    pad_targets: List[Tuple[int, ...]] = []
    attention: List[Tuple[int, ...]] = []
    loss: List[Tuple[int, ...]] = []
    for inputs, targets in zip(input_rows, target_rows):
        padding = width - len(inputs)
        pad_inputs.append(inputs + (pad_token_id,) * padding)
        pad_targets.append(targets + (pad_token_id,) * padding)
        attention.append((1,) * len(inputs) + (0,) * padding)
        loss.append((1,) * len(targets) + (0,) * padding)

    return TokenBatch(
        split=split,
        batch_index=batch_index,
        epoch=epoch,
        sequence_ids=tuple(sequence.sequence_id for sequence in sequences),
        book_ids=tuple(sequence.book_id for sequence in sequences),
        chapter_keys=tuple(sequence.chapter_key for sequence in sequences),
        paragraph_keys=tuple(
            (
                sequence.book_id,
                sequence.chapter_index,
                sequence.paragraph_index,
            )
            for sequence in sequences
        ),
        input_ids=tuple(pad_inputs),
        target_ids=tuple(pad_targets),
        attention_mask=tuple(attention),
        loss_mask=tuple(loss),
        pad_token_id=pad_token_id,
        context_length=context_length,
    )


def iter_batches(
    split: DatasetSplit,
    *,
    batch_size: int = 8,
    seed: int = DEFAULT_SEED,
    epoch: int = 0,
    shuffle: bool = True,
    drop_last: bool = False,
    pad_token_id: Optional[int] = None,
    context_length: Optional[int] = None,
) -> Iterator[TokenBatch]:
    """Yield deterministic causal batches for one split and epoch.

    The final incomplete batch is retained by default; pass ``drop_last=True``
    to skip it.  When ``shuffle`` is false, sequences are emitted in stored
    order (chapter, paragraph, window).
    """
    if not isinstance(split, DatasetSplit):
        raise TypeError("split must be a DatasetSplit.")
    size = _validate_batch_size(batch_size)
    epoch = _validate_epoch(epoch)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer.")
    if not split.sequences:
        return

    if pad_token_id is None:
        raise ValueError("pad_token_id is required to collate batches.")
    if context_length is None:
        context_length = max(sequence.token_count for sequence in split.sequences) - 1
    if (
        not isinstance(context_length, int)
        or isinstance(context_length, bool)
        or context_length < 1
    ):
        raise ValueError("context_length must be a positive integer.")

    order = (
        deterministic_order(len(split.sequences), seed, epoch)
        if shuffle
        else tuple(range(len(split.sequences)))
    )
    position = 0
    index = 0
    while position < len(order):
        chunk = order[position : position + size]
        position += size
        if drop_last and len(chunk) < size:
            break
        sequences = [split.sequences[item] for item in chunk]
        yield _batch_from_sequences(
            split.name,
            sequences,
            batch_index=index,
            epoch=epoch,
            pad_token_id=pad_token_id,
            context_length=context_length,
        )
        index += 1


def dataset_batches(
    dataset: PreparedDataset,
    split_name: str,
    *,
    batch_size: int = 8,
    seed: Optional[int] = None,
    epoch: int = 0,
    shuffle: bool = True,
    drop_last: bool = False,
) -> Iterator[TokenBatch]:
    """Yield batches directly from a prepared dataset split."""
    split = dataset.split(split_name)
    selected_seed = dataset.config.seed if seed is None else seed
    return iter_batches(
        split,
        batch_size=batch_size,
        seed=selected_seed,
        epoch=epoch,
        shuffle=shuffle,
        drop_last=drop_last,
        pad_token_id=dataset.pad_token_id,
        context_length=dataset.config.context_length,
    )


def batch_summary(batch: TokenBatch) -> Dict[str, Any]:
    """Return a text-free summary for inspection commands and reports."""
    return {
        "split": batch.split,
        "batch_index": batch.batch_index,
        "epoch": batch.epoch,
        "batch_size": batch.batch_size,
        "width": batch.width,
        "padded": batch.padded,
        "real_tokens": batch.real_token_count,
        "target_tokens": batch.target_token_count,
        "padding_tokens": batch.padding_token_count,
        "sequence_ids": list(batch.sequence_ids),
        "book_ids": list(batch.book_ids),
        "chapter_keys": [list(key) for key in batch.chapter_keys],
        "paragraph_keys": [list(key) for key in batch.paragraph_keys],
    }
