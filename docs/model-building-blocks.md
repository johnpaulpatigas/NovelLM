# Decoder-only Transformer building blocks (M3.2)

M3.2 adds the fundamental components needed by a future decoder-only
Transformer. It does **not** assemble a full language model and does not run
training.

## Components

Implemented in `novellm/model/`:

- `TransformerConfig` (`config.py`) — validated shape/regularization settings.
- `TokenEmbedding` (`embeddings.py`) — learned token table.
- `PositionalEmbedding` (`embeddings.py`) — learned absolute positions.
- `CausalSelfAttention` / `MultiHeadCausalSelfAttention` (`attention.py`).
- `FeedForwardNetwork` (`feedforward.py`) — position-wise GELU MLP.
- `LayerNorm` (`normalization.py`).
- `TransformerBlock` (`transformer_block.py`) — Pre-LN decoder block.
- `NovelLM` (`language_model.py`) — complete M3.3 assembled model.
- `causal_language_model_loss` (`loss.py`) — masked next-token loss helper.

## Configuration

The default NovelLM config is conservative for an 8 GB M1:

```python
from novellm.model import TransformerConfig

config = TransformerConfig.for_novellm_bpe_2048()
# vocab_size=2048, d_model=128, n_heads=4, d_ff=512, n_layers=2, max_seq_len=128
```

`vocab_size` defaults to 2048 to match the selected BPE-2048 tokenizer. Small
alternative dimensions are allowed in tests.

### Dimensions

- `d_model` is the width of token/hidden vectors.
- `n_heads` is the number of parallel attention heads.
- `head_dim = d_model // n_heads` is the per-head width.
- `d_model` must be divisible by `n_heads` so each head has the same integer
  dimension.

With the default config, `d_model=128` and `n_heads=4`, so each head attends
with 32-dimensional query/key/value vectors.

## Token and positional embeddings

- Token embedding input: `[B, T]` integer token IDs.
- Token embedding output: `[B, T, D]`.
- Positional embedding adds learned absolute positions `0..T-1` for each
  sequence and returns `[B, T, D]`.

Learned absolute positions are simple and work well for fixed training windows,
but they do not generalize beyond `max_seq_len`. For longer novel generation,
this means the model would need a larger configured maximum length, windowing,
or a different positional scheme in a future milestone.

## Causal attention

Attention is implemented from scratch with PyTorch tensor operations:

```text
Q = XW_Q,  K = XW_K,  V = XW_V
Attention(Q, K, V) = softmax((QK^T / sqrt(d_k)) + M) V
```

The causal mask `M` blocks positions where `key_index > query_index`, so a
token cannot attend to future tokens.

### Dataset mask semantics

M3.1 batches expose two masks:

- `attention_mask` (`[B, T]`, 1=real, 0=right-padding): used by attention as a
  key-padding mask so padded positions cannot be attended to.
- `loss_mask` (`[B, T]`, 1=real target, 0=padding): **not** used by attention.
  It is reserved for future training loss computation.

The masks have the same values for right-padded causal windows, but they are
kept separate because their responsibilities differ.

## Feed-forward network

The position-wise FFN uses the conventional two-layer form:

```text
FFN(x) = W2(GELU(W1(x) + b1)) + b2
```

It is applied independently to each sequence position.

## Transformer block (Pre-LN)

The block uses pre-normalization:

```text
x1 = x + Attention(LN1(x))
x2 = x1 + FFN(LN2(x1))
```

Pre-LN keeps the residual path clean and is numerically stable for decoder-only
Transformers.

## Scope limits

M3.2 itself did not assemble a full language model or run training. M3.3 builds
the complete forward pass on these components: `NovelLM` adds token and
positional embeddings, a configurable stack of blocks, a final LayerNorm, a
vocabulary projection, weight tying, and a masked causal loss helper. See
[`language-model.md`](language-model.md).

Still not included in M3.2 or M3.3:

- no optimizer, training loop, checkpoint system, or corpus training
- no generation or sampling interface
- no cross-attention
- no RoPE/ALiBi/sinusoidal positions
- no KV cache
