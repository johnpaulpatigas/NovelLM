# Complete decoder-only language model (M3.3)

M3.3 assembles the M3.2 building blocks into a complete, randomly initialized
decoder-only Transformer language model. It supports a full autoregressive
forward pass, causal next-token logits, attention-mask propagation, an optional
masked causal loss for alignment checks, and parameter inspection.

It does **not** train the model. There is no optimizer, training loop,
checkpoint format, corpus training, generation interface, or sampling.

## Architecture

```text
Input token IDs [B, T]
        │
        ▼
Token Embeddings                  TokenEmbedding
        │
        ▼
Learned Positional Embeddings     PositionalEmbedding
        │
        ▼
Embedding Dropout
        │
        ▼
Pre-LN Transformer Block 1        TransformerBlock
        │
        ▼
Pre-LN Transformer Block 2
        │
       ...
        │
        ▼
Pre-LN Transformer Block N
        │
        ▼
Final LayerNorm                   LayerNorm
        │
        ▼
Vocabulary Projection             Linear(d_model, vocab_size)
        │
        ▼
Raw Logits [B, T, vocab_size]
```

Every block is the M3.2 Pre-LN block:

```text
x1 = x + Attention(LN1(x))
x2 = x1 + FFN(LN2(x1))
```

There is no encoder, cross-attention, or encoder-decoder attention.

## Input and output shapes

| Tensor | Shape | Meaning |
|---|---|---|
| `token_ids` | `[B, T]` | Integer token IDs |
| `attention_mask` | `[B, T]` | `1` = real token, `0` = right-padding |
| `logits` | `[B, T, vocab_size]` | Raw next-token scores |
| `target_ids` | `[B, T]` | Already-shifted next-token targets |
| `loss_mask` | `[B, T]` | `1` = valid target, `0` = excluded |

`T` must be at least 1 and at most `max_seq_len`. Token IDs must be in
`[0, vocab_size)`. The model returns raw logits; softmax is **not** applied
inside the model.

## Configuration

`TransformerConfig` gains one field, `n_layers`, the number of stacked
Transformer blocks. It must be a positive integer.

Default NovelLM BPE-2048 configuration:

| Parameter | Value |
|---|---:|
| `vocab_size` | 2,048 |
| `d_model` | 128 |
| `n_heads` | 4 |
| `head_dim` | 32 |
| `d_ff` | 512 |
| `n_layers` | 2 |
| `max_seq_len` | 128 |
| `dropout` | 0.1 |
| `layer_norm_eps` | 1e-5 |
| `pad_token_id` | 256 |

Small configurations are allowed in tests. The default is deliberately
conservative for an 8 GB M1 machine and is not a production or training-tuned
model size.

## Vocabulary projection and weight tying

The output head is a linear projection:

\[
\text{logits} = hW_{\text{vocab}} + b_{\text{vocab}}
\]

where `h` has shape `[B, T, D]`, `W_vocab` has shape `[D, vocab_size]`, and
the logits have shape `[B, T, vocab_size]`.

By default, `NovelLM(config, tie_weights=True)` ties the input token embedding
table to the vocabulary projection weight. The two modules hold the **same
`torch.nn.Parameter` object**, not two copies:

```python
model.vocabulary_projection.weight is model.token_embedding.weight  # True
```

Consequences:

- PyTorch deduplicates shared parameters in `parameters()` and
  `named_parameters()`, so the total unique parameter count does not
  double-count the shared matrix.
- Gradients from the embedding lookup and the output projection accumulate
  into the same `.grad`.
- The projection bias is not tied and remains a separate parameter.
- State serialization can rely on PyTorch storing the shared parameter once.

The padding row receives special attention. `TokenEmbedding` uses
`pad_token_id` as `padding_idx`, initializes that row to zeros, and suppresses
the embedding-path gradient for it. With tying enabled, the output projection
can still send gradient to the shared row. A future training loop should
re-zero the padding row after each update if a strictly zero padding vector is
required. This milestone only runs forward passes and does not update any
parameter.

`tie_weights=False` is available for inspection and tests, but the default is
tied because it is clean here and avoids duplicating the largest matrix.

## Initialization

Construction is deterministic under a fixed `torch.manual_seed(...)`. No
exotic initialization is used:

- Token embeddings and positional embeddings: normal distribution with
  mean 0 and standard deviation 0.02 (M3.2 behavior). The padding row starts at
  zero.
- Linear layers (attention projections, FFN, output projection): PyTorch
  `nn.Linear` default initialization.
- When weights are tied, the output projection weight is replaced by the
  embedding parameter; its bias keeps the `nn.Linear` default.
- LayerNorm weight starts at one and bias at zero (M3.2 behavior).

The model is randomly initialized. It has not been trained, and its logits have
no language ability.

## Causal behavior

Causality is enforced at every attention block by the M3.2 causal mask, which
prevents query position `t` from attending to any key position greater than
`t`. The assembled model is tested end to end:

- A fixed sequence is run in evaluation mode.
- Only future token positions are changed.
- Logits at every earlier position must remain unchanged.
- The same check is applied after each Transformer layer, not only after
  attention, so no residual or embedding path leaks future information.
- The final position still attends to all preceding valid positions.

Padding is a separate concern: `attention_mask` is a key-padding mask. A padded
key position receives zero attention weight in every layer, and changing token
IDs at masked positions does not change real-position logits.

## Attention-mask handling

The M3.1 `attention_mask` is passed unchanged to every Transformer block. It
has shape `[B, T]` and uses `1` for real tokens and `0` for right-padding.

The dataset also exposes a separate `loss_mask`. It is **not** passed to
attention. `attention_mask` controls information flow; `loss_mask` controls
which target positions contribute to the objective.

For a fully masked query row, the M3.2 attention code produces zero attention
weights rather than NaNs. The resulting logits are finite, though those
positions should normally be excluded from the loss.

## Loss alignment

`causal_language_model_loss(logits, target_ids, loss_mask=None)` computes the
masked mean next-token cross-entropy from raw logits. It never applies softmax
itself; PyTorch's cross-entropy does the numerically stable log-softmax.

The M3.1 `TokenBatch` already shifts the sequence:

```text
input_ids  = tokens[:-1]
target_ids = tokens[1:]
logits[t] predicts target_ids[t]
```

Therefore pass `batch.target_ids` and `batch.loss_mask` directly. Do not shift
them a second time:

```python
loss = causal_language_model_loss(
    logits, batch_target_ids, batch_loss_mask
)
```

For a raw, unshifted token sequence, perform the single shift at the call
boundary:

```python
loss = causal_language_model_loss(logits[:, :-1, :], tokens[:, 1:])
```

This is the conceptual objective

\[
\mathcal{L}
=
\operatorname{CrossEntropy}
\left(
\text{logits}_{[:, :-1, :]},
\text{tokens}_{[:, 1:]}
\right)
\]

Aggregation is the sum of per-position negative log-likelihoods over valid
positions divided by the number of valid targets. Padded positions never
contribute. If the mask contains no valid target positions, the helper raises
`ValueError` instead of returning NaN.

## Parameter counts

Actual default two-layer model counts, measured from the constructed model:

| Component | Parameters |
|---|---:|
| Token embedding | 262,144 |
| Positional embedding | 16,384 |
| Attention, 2 layers (66,048 each) | 132,096 |
| Feed-forward, 2 layers (`131,712` each) | 263,424 |
| Block LayerNorms, 2 layers (512 each) | 1,024 |
| Final LayerNorm | 256 |
| Vocabulary projection bias | 2,048 |
| Vocabulary projection weight | shared with token embedding |
| **Total unique (tied)** | **677,376** |
| **Trainable (tied)** | **677,376** |
| **Total unique (untied)** | **939,520** |

The per-layer attention count includes query, key, value, and output
projections with biases. The per-layer feed-forward count includes both linear
layers with biases. When weights are untied, the output projection adds a
second 262,144-parameter weight matrix.

`NovelLM.parameter_summary()` returns these values plus the per-layer lists and
the shared-parameter count.

## Memory estimates

Parameter storage only:

| Precision | Tied parameters | Approximate storage |
|---|---:|---:|
| float32 | 677,376 | 2,709,504 bytes (about 2.71 MB / 2.58 MiB) |
| float16 | 677,376 | 1,354,752 bytes (about 1.35 MB / 1.29 MiB) |

The float16 value is an arithmetic estimate, not a tested mixed-precision
model.

Example forward-pass activation sizes for the default config with `B = 8` and
`T = 128`, float32:

| Tensor | Shape | Elements | Approximate size |
|---|---|---:|---:|
| Token embeddings | `[8, 128, 128]` | 131,072 | 0.5 MiB |
| Attention scores per layer | `[8, 4, 128, 128]` | 524,288 | 2 MiB |
| FFN hidden per layer | `[8, 128, 512]` | 524,288 | 2 MiB |
| Logits | `[8, 128, 2048]` | 2,097,152 | 8 MiB |

Parameter memory is **not** total training memory. A future training run also
needs:

- gradients, roughly one float32 tensor per trainable parameter;
- optimizer state (for example AdamW keeps two additional moments per
  parameter);
- activation tensors retained for backward, which can be several times the
  forward activation size;
- temporary attention tensors proportional to `B * n_heads * T * T`;
- allocator and runtime overhead.

A small parameter count therefore does not by itself prove that a given batch
size and context length will fit comfortably. No full training benchmark is
performed in this milestone.

## CPU and MPS verification

The M3.3 tests run the assembled model on CPU. They verify finite logits,
finite masked loss, finite gradients after backward, correct device placement,
deterministic evaluation mode, and active dropout in training mode.

When Apple MPS is available, an additional integration test moves a real M3.1
`TokenBatch` and the model to MPS, runs forward, computes the masked loss, runs
backward, and checks finite gradients. If MPS is unavailable, that test is
reported as skipped. CPU and MPS results are not required to be bitwise equal.

## Current limitations

- The model is randomly initialized and untrained. It cannot generate
  coherent English, dialogue, or narrative.
- No optimizer, scheduler, training loop, gradient accumulation, checkpoint
  implementation, or corpus training exists yet.
- Autoregressive text generation is available in `novellm/generation/` and
  `python -m novellm transformer generate` (see [`text-generation.md`](text-generation.md)),
  but a randomly initialized or untrained model will still produce incoherent output.
- Learned absolute positional embeddings cannot represent positions beyond
  `max_seq_len` (128 in the default config).
- There is no KV cache, sliding-window attention, or long-context mechanism.
- Tied weights interact with the padding row as described above; a future
  training loop must decide how to keep that row well-defined.
- MPS kernels can differ numerically from CPU kernels.
- The default configuration is small and exists to validate the architecture,
  not to make a quality claim.
