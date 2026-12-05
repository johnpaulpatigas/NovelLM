"""Complete decoder-only Transformer language model for NovelLM (M3.3).

The model assembles the M3.2 building blocks into a single forward pass::

    token IDs [B, T]
        -> token embeddings + learned positional embeddings + dropout
        -> N Pre-LN Transformer blocks
        -> final LayerNorm
        -> vocabulary projection
        -> raw logits [B, T, vocab_size]

No softmax is applied inside the model. Training objectives should use the
masked causal loss helper in :mod:`novellm.model.loss`.

The model is randomly initialized and has not been trained. It does not
implement an optimizer, training loop, checkpoint format, or generation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from torch import Tensor, nn

from novellm.model.config import TransformerConfig
from novellm.model.embeddings import PositionalEmbedding, TokenEmbedding
from novellm.model.normalization import LayerNorm
from novellm.model.transformer_block import TransformerBlock


class NovelLM(nn.Module):
    """A complete randomly initialized decoder-only Transformer language model.

    Args:
        config: Validated model shape and regularization settings.
        tie_weights: When true (the default), the input token embedding table
            and the vocabulary projection weight are the exact same
            :class:`torch.nn.Parameter`. This is conventional for small
            language models and avoids duplicating the largest parameter
            matrix. The projection bias remains a separate parameter.

    Forward:
        ``forward(token_ids, attention_mask=None)`` accepts integer token IDs
        with shape ``[B, T]`` and returns raw logits with shape
        ``[B, T, vocab_size]``. ``attention_mask`` follows the M3.1 dataset
        convention: shape ``[B, T]`` where ``1`` marks a real token and ``0``
        marks right-padding. It is propagated unchanged to every Transformer
        block, where it acts as a key-padding mask.

    Padding behavior:
        ``TokenEmbedding`` receives the configured ``pad_token_id`` as its
        ``padding_idx``, so the padding row is initialized to zeros and its
        embedding-path gradient is suppressed. With weight tying enabled, the
        shared row can still receive a gradient through the vocabulary
        projection. The M3.4 training engine intentionally does **not** re-zero
        that row after an update: padding is already excluded structurally by
        the attention key mask and the target loss mask, and silently mutating
        one row of a tied weight would make the optimizer state inconsistent
        with the parameters. The tie itself is never broken by training.
    """

    def __init__(self, config: TransformerConfig, *, tie_weights: bool = True):
        super().__init__()
        if not isinstance(config, TransformerConfig):
            raise TypeError("config must be a TransformerConfig.")
        if not isinstance(tie_weights, bool):
            raise TypeError("tie_weights must be a bool.")

        self.config = config
        self.tie_weights = tie_weights

        self.token_embedding = TokenEmbedding(
            config.vocab_size,
            config.d_model,
            padding_idx=config.pad_token_id,
        )
        self.positional_embedding = PositionalEmbedding(
            config.max_seq_len,
            config.d_model,
        )
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.final_norm = LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.vocabulary_projection = nn.Linear(config.d_model, config.vocab_size)

        if tie_weights:
            # Assign the same Parameter object, not a copy. PyTorch deduplicates
            # shared parameters in ``parameters()`` and ``named_parameters()``,
            # so unique parameter counting is not double-counted.
            self.vocabulary_projection.weight = self.token_embedding.weight

    @property
    def n_layers(self) -> int:
        """Return the configured number of Transformer blocks."""
        return len(self.blocks)

    def _validate_attention_mask(self, attention_mask: Tensor, token_ids: Tensor) -> None:
        if not isinstance(attention_mask, Tensor):
            raise TypeError("attention_mask must be a torch.Tensor or None.")
        if attention_mask.ndim == 2:
            expected = tuple(token_ids.shape)
            if tuple(attention_mask.shape) != expected:
                raise ValueError(
                    "A 2D attention_mask must have shape [batch_size, seq_len] "
                    "= {}; got {}.".format(expected, tuple(attention_mask.shape))
                )

    def forward(
        self,
        token_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Run a full autoregressive forward pass.

        Args:
            token_ids: Integer token IDs with shape ``[B, T]``. Every ID must
                be in ``[0, vocab_size)`` and ``T`` must not exceed
                ``max_seq_len``.
            attention_mask: Optional key-padding mask with shape ``[B, T]``.

        Returns:
            Raw logits with shape ``[B, T, vocab_size]``. No softmax is
            applied.
        """
        token_embeddings = self.token_embedding(token_ids)
        position_embeddings = self.positional_embedding(token_embeddings)
        hidden = self.embedding_dropout(token_embeddings + position_embeddings)

        if attention_mask is not None:
            self._validate_attention_mask(attention_mask, token_ids)

        for block in self.blocks:
            hidden, _ = block(hidden, attention_mask=attention_mask)

        hidden = self.final_norm(hidden)
        return self.vocabulary_projection(hidden)

    def parameter_summary(self) -> Dict[str, Any]:
        """Return an architecture and parameter-count summary.

        Counts are plain Python integers derived from the live parameters.
        Shared parameters are counted only once in
        ``total_unique_parameters`` because PyTorch deduplicates them.
        """

        def count_module(module: nn.Module) -> int:
            return sum(parameter.numel() for parameter in module.parameters())

        per_layer_attention: List[int] = [
            count_module(block.self_attention) for block in self.blocks
        ]
        per_layer_feedforward: List[int] = [
            count_module(block.feed_forward) for block in self.blocks
        ]
        per_layer_normalization: List[int] = [
            block.ln1.weight.numel()
            + block.ln1.bias.numel()
            + block.ln2.weight.numel()
            + block.ln2.bias.numel()
            for block in self.blocks
        ]

        token_embedding_parameters = self.token_embedding.weight.numel()
        positional_embedding_parameters = self.positional_embedding.weight.numel()
        vocabulary_projection_parameters = (
            self.vocabulary_projection.weight.numel()
            + self.vocabulary_projection.bias.numel()
        )
        final_normalization_parameters = count_module(self.final_norm)
        normalization_parameters = (
            sum(per_layer_normalization) + final_normalization_parameters
        )
        shared_parameters = token_embedding_parameters if self.tie_weights else 0

        total_unique_parameters = sum(
            parameter.numel() for parameter in self.parameters()
        )
        trainable_parameters = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

        return {
            "vocab_size": self.config.vocab_size,
            "d_model": self.config.d_model,
            "n_heads": self.config.n_heads,
            "head_dim": self.config.head_dim,
            "d_ff": self.config.d_ff,
            "n_layers": self.n_layers,
            "max_seq_len": self.config.max_seq_len,
            "dropout": self.config.dropout,
            "pad_token_id": self.config.pad_token_id,
            "tied_embeddings": self.tie_weights,
            "total_unique_parameters": total_unique_parameters,
            "trainable_parameters": trainable_parameters,
            "token_embedding_parameters": token_embedding_parameters,
            "positional_embedding_parameters": positional_embedding_parameters,
            "per_layer_attention_parameters": per_layer_attention,
            "per_layer_feedforward_parameters": per_layer_feedforward,
            "per_layer_normalization_parameters": per_layer_normalization,
            "normalization_parameters": normalization_parameters,
            "final_normalization_parameters": final_normalization_parameters,
            "vocabulary_projection_parameters": vocabulary_projection_parameters,
            "shared_parameters": shared_parameters,
        }
