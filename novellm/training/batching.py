"""Stateful deterministic shuffled batching for training character pairs."""

from typing import Dict

import torch
from torch import Tensor


class StatefulBatchSampler:
    """Shuffle each epoch and retain the final incomplete batch."""

    def __init__(self, sample_count: int, batch_size: int, seed: int) -> None:
        if sample_count < 1:
            raise ValueError("A batch sampler requires at least one training example.")
        if batch_size < 1:
            raise ValueError("Batch size must be positive.")
        self.sample_count = sample_count
        self.batch_size = batch_size
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(seed)
        self.permutation = torch.randperm(sample_count, generator=self.generator)
        self.cursor = 0

    def next_indices(self) -> Tensor:
        """Return the next slice of the current permutation."""
        if self.cursor >= self.sample_count:
            self.permutation = torch.randperm(
                self.sample_count, generator=self.generator
            )
            self.cursor = 0
        end = min(self.cursor + self.batch_size, self.sample_count)
        indices = self.permutation[self.cursor:end]
        self.cursor = end
        return indices

    def state_dict(self) -> Dict[str, object]:
        """Capture sampler progress and its dedicated generator state."""
        return {
            "sample_count": self.sample_count,
            "batch_size": self.batch_size,
            "permutation": self.permutation.clone(),
            "cursor": self.cursor,
            "generator_state": self.generator.get_state().clone(),
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        """Restore sampler state after validating dimensions and cursor."""
        if state.get("sample_count") != self.sample_count:
            raise ValueError("Checkpoint sampler size does not match the training dataset.")
        if state.get("batch_size") != self.batch_size:
            raise ValueError("Checkpoint batch size does not match the current configuration.")
        permutation = state.get("permutation")
        generator_state = state.get("generator_state")
        cursor = state.get("cursor")
        if not isinstance(permutation, Tensor) or permutation.shape != (self.sample_count,):
            raise ValueError("Checkpoint contains an invalid batch permutation.")
        if not isinstance(generator_state, Tensor):
            raise ValueError("Checkpoint is missing the batch generator state.")
        if not isinstance(cursor, int) or cursor < 0 or cursor > self.sample_count:
            raise ValueError("Checkpoint contains an invalid batch cursor.")
        if sorted(permutation.tolist()) != list(range(self.sample_count)):
            raise ValueError("Checkpoint batch permutation is not a valid index ordering.")
        self.permutation = permutation.to(dtype=torch.long, device="cpu")
        self.cursor = cursor
        self.generator.set_state(generator_state.cpu())
