"""Pre-normalization decoder-only Transformer block.

The block follows the standard Pre-LN decoder-only structure:

    x1 = x + Attention(LN1(x))
    x2 = x1 + FFN(LN2(x1))

No cross-attention, encoder-decoder attention, or language-model output head
is implemented here.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from torch import Tensor, nn

from novellm.model.attention import MultiHeadCausalSelfAttention
from novellm.model.config import TransformerConfig
from novellm.model.feedforward import FeedForwardNetwork
from novellm.model.normalization import LayerNorm


class TransformerBlock(nn.Module):
    """One decoder-only Pre-LN Transformer block."""

    def __init__(
        self,
        config: Optional[TransformerConfig] = None,
        *,
        d_model: Optional[int] = None,
        n_heads: Optional[int] = None,
        d_ff: Optional[int] = None,
        dropout: Optional[float] = None,
        layer_norm_eps: Optional[float] = None,
    ):
        super().__init__()
        if config is None:
            config = TransformerConfig(
                vocab_size=2048,
                d_model=128 if d_model is None else d_model,
                n_heads=4 if n_heads is None else n_heads,
                d_ff=512 if d_ff is None else d_ff,
                max_seq_len=128,
                dropout=0.0 if dropout is None else dropout,
                layer_norm_eps=1e-5 if layer_norm_eps is None else layer_norm_eps,
                pad_token_id=256,
            )
        else:
            if any(value is not None for value in (d_model, n_heads, d_ff, dropout, layer_norm_eps)):
                raise ValueError("Pass either config or individual fields, not both.")

        self.config = config
        self.ln1 = LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.self_attention = MultiHeadCausalSelfAttention(
            d_model=config.d_model,
            n_heads=config.n_heads,
            dropout=config.dropout,
        )
        self.ln2 = LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.feed_forward = FeedForwardNetwork(
            d_model=config.d_model,
            d_ff=config.d_ff,
            dropout=config.dropout,
        )

    @property
    def d_model(self) -> int:
        return self.config.d_model

    def forward(
        self,
        x: Tensor,
        attention_mask: Optional[Tensor] = None,
        *,
        past_key_value: Optional[Tuple[Tensor, Tensor]] = None,
        return_attention: bool = False,
    ) -> Tuple[Tensor, Optional[Tensor], Optional[Tuple[Tensor, Tensor]]]:
        if not isinstance(x, Tensor):
            raise TypeError("x must be a torch.Tensor.")
        if x.ndim != 3 or x.shape[-1] != self.config.d_model:
            raise ValueError(
                "x must have shape [batch_size, seq_len, {}]; got {}.".format(
                    self.config.d_model, tuple(x.shape)
                )
            )

        attention_input = self.ln1(x)
        attention_output, attention_weights, present = self.self_attention(
            attention_input,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            return_attention=return_attention,
        )
        x = x + attention_output

        feed_forward_input = self.ln2(x)
        x = x + self.feed_forward(feed_forward_input)
        return x, attention_weights, present
