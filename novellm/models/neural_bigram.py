"""A one-character-context neural language model."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class NeuralBigramModel(nn.Module):
    """Map one character ID through an embedding and linear logits layer."""

    embedding_dim = 64

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        if not isinstance(vocab_size, int) or isinstance(vocab_size, bool) or vocab_size < 1:
            raise ValueError("Vocabulary size must be a positive integer.")
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, self.embedding_dim)
        self.output_projection = nn.Linear(self.embedding_dim, vocab_size)

    def forward(self, character_ids: Tensor) -> Tensor:
        """Return unnormalized next-character logits for a batch of IDs."""
        if not isinstance(character_ids, Tensor):
            raise TypeError("Character IDs must be a PyTorch tensor.")
        if character_ids.ndim != 1:
            raise ValueError("Character IDs must have shape [batch_size].")
        if character_ids.numel() == 0:
            raise ValueError("Character ID batches cannot be empty.")
        integer_dtypes = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
        if character_ids.dtype not in integer_dtypes:
            raise TypeError("Character IDs must use an integer tensor dtype.")
        minimum = int(character_ids.min().item())
        maximum = int(character_ids.max().item())
        if minimum < 0 or maximum >= self.vocab_size:
            raise ValueError(
                "Character IDs must be in [0, {}); received range [{}, {}].".format(
                    self.vocab_size, minimum, maximum
                )
            )
        embeddings = self.embedding(character_ids.to(dtype=torch.long))
        return self.output_projection(embeddings)


def next_character_loss(logits: Tensor, targets: Tensor) -> Tensor:
    """Calculate validated scalar cross-entropy for next-character targets."""
    if not isinstance(logits, Tensor) or not isinstance(targets, Tensor):
        raise TypeError("Logits and targets must be PyTorch tensors.")
    if logits.ndim != 2 or logits.shape[1] < 1:
        raise ValueError("Logits must have shape [batch_size, vocab_size].")
    if targets.ndim != 1:
        raise ValueError("Targets must have shape [batch_size].")
    if logits.shape[0] == 0 or targets.shape[0] != logits.shape[0]:
        raise ValueError("Logits and targets must have the same non-empty batch size.")
    if targets.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise TypeError("Targets must use an integer tensor dtype.")
    targets = targets.to(device=logits.device, dtype=torch.long)
    minimum = int(targets.min().item())
    maximum = int(targets.max().item())
    if minimum < 0 or maximum >= logits.shape[1]:
        raise ValueError(
            "Target IDs must be in [0, {}); received range [{}, {}].".format(
                logits.shape[1], minimum, maximum
            )
        )
    return F.cross_entropy(logits, targets)
