"""Validated configuration for decoder-only Transformer building blocks.

The configuration is intentionally small and explicit. It defines the shape
and regularization settings used by the M3.2 building blocks and is
validated up front so components can fail early with clear errors.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass(frozen=True)
class TransformerConfig:
    """Shape and regularization settings for a decoder-only Transformer.

    Attributes:
        vocab_size: Number of token IDs in the embedding table. The default
            NovelLM tokenizer is BPE-2048, so the default configuration uses
            2048. The field is configurable for small unit tests.
        d_model: Width of token representations (embedding/model dimension).
        n_heads: Number of attention heads. Each head has dimension
            ``d_model // n_heads``, so ``d_model`` must be divisible by
            ``n_heads``.
        d_ff: Width of the position-wise feed-forward hidden layer.
        n_layers: Number of stacked Pre-LN Transformer blocks. Must be
            positive.
        max_seq_len: Maximum supported sequence length for positional
            embeddings. Learned absolute positions cannot represent positions
            beyond this limit.
        dropout: Dropout probability applied to attention weights/projections
            and feed-forward activations. ``0.0`` disables dropout.
        layer_norm_eps: Small constant added inside layer normalization for
            numerical stability.
        pad_token_id: Token ID used for padding in prepared datasets.
    """

    vocab_size: int = 2048
    d_model: int = 128
    n_heads: int = 4
    d_ff: int = 512
    n_layers: int = 2
    max_seq_len: int = 128
    dropout: float = 0.1
    layer_norm_eps: float = 1e-5
    pad_token_id: int = 256

    def __post_init__(self) -> None:
        self._validate_positive_int("vocab_size", self.vocab_size)
        self._validate_positive_int("d_model", self.d_model)
        self._validate_positive_int("n_heads", self.n_heads)
        self._validate_positive_int("d_ff", self.d_ff)
        self._validate_positive_int("n_layers", self.n_layers)
        self._validate_positive_int("max_seq_len", self.max_seq_len)
        self._validate_positive_int("pad_token_id", self.pad_token_id, minimum=0)

        if self.d_model % self.n_heads != 0:
            raise ValueError(
                "d_model must be divisible by n_heads so each head has an "
                "integer width; got d_model={} and n_heads={}.".format(
                    self.d_model, self.n_heads
                )
            )
        if self.pad_token_id >= self.vocab_size:
            raise ValueError(
                "pad_token_id must be a valid token ID inside the vocabulary; "
                "got pad_token_id={} but vocab_size={}.".format(
                    self.pad_token_id, self.vocab_size
                )
            )
        if not isinstance(self.dropout, (int, float)) or isinstance(self.dropout, bool):
            raise ValueError("dropout must be a float in the range [0.0, 1.0).")
        dropout = float(self.dropout)
        if not math.isfinite(dropout) or dropout < 0.0 or dropout >= 1.0:
            raise ValueError("dropout must be a float in the range [0.0, 1.0).")
        object.__setattr__(self, "dropout", dropout)

        if not isinstance(self.layer_norm_eps, (int, float)) or isinstance(
            self.layer_norm_eps, bool
        ):
            raise ValueError("layer_norm_eps must be a finite float greater than 0.")
        eps = float(self.layer_norm_eps)
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError("layer_norm_eps must be a finite float greater than 0.")
        object.__setattr__(self, "layer_norm_eps", eps)

    @staticmethod
    def _validate_positive_int(name: str, value: object, minimum: int = 1) -> None:
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            comparator = "non-negative" if minimum == 0 else "positive"
            raise ValueError("{} must be a {} integer.".format(name, comparator))

    @property
    def head_dim(self) -> int:
        """Return the per-head dimension used by scaled dot-product attention."""
        return self.d_model // self.n_heads

    @property
    def causal(self) -> bool:
        """M3.2 implements decoder-only causal attention only."""
        return True

    def to_dict(self) -> Dict[str, Any]:
        """Return a plain-JSON-friendly representation of the config."""
        return asdict(self)

    @classmethod
    def for_novellm_bpe_2048(cls, **overrides: Any) -> "TransformerConfig":
        """Return the conservative default config for the BPE-2048 tokenizer.

        The default is intentionally small for an 8 GB M1 machine:
        128-dim embeddings, 4 heads (32 dims per head), 512-dim feed-forward,
        2 Transformer blocks, and 128-token maximum context length. This is a
        building-block config, not a production or training-tuned model size.
        """
        values: Dict[str, Any] = {
            "vocab_size": 2048,
            "d_model": 128,
            "n_heads": 4,
            "d_ff": 512,
            "n_layers": 2,
            "max_seq_len": 128,
            "dropout": 0.1,
            "layer_norm_eps": 1e-5,
            "pad_token_id": 256,
        }
        values.update(overrides)
        config = cls(**values)
        if config.vocab_size != 2048:
            raise ValueError(
                "The default NovelLM BPE-2048 configuration requires "
                "vocab_size=2048; got {}.".format(config.vocab_size)
            )
        return config

    @classmethod
    def for_novellm_literary_small(cls, **overrides: Any) -> "TransformerConfig":
        """Return a literary-scale configuration for M3.6 on 8 GB M1 hardware.

        Scales capacity and context beyond the M3.2 building-block default:
        256-dim embeddings, 8 heads (32 dims per head), 1024-dim feed-forward,
        4 Transformer blocks, and 256-token maximum context length.
        """
        values: Dict[str, Any] = {
            "vocab_size": 2048,
            "d_model": 256,
            "n_heads": 8,
            "d_ff": 1024,
            "n_layers": 4,
            "max_seq_len": 256,
            "dropout": 0.1,
            "layer_norm_eps": 1e-5,
            "pad_token_id": 256,
        }
        values.update(overrides)
        return cls(**values)


DEFAULT_CONFIG = TransformerConfig.for_novellm_bpe_2048()
