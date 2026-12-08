# NovelLM Text Generation (M3.5)

This document describes how to load a trained NovelLM Transformer checkpoint and matching tokenizer to generate English text autoregressively.

## Overview

NovelLM's generation module (`novellm/generation/`) provides:

- `GenerationConfig`: Validated configuration for `max_new_tokens`, `temperature`, `top_k`, `top_p`, `repetition_penalty`, `min_new_tokens`, `no_repeat_ngram_size`, `mask_invalid_utf8_bytes`, `seed`, `greedy`, and `stop_on_eos`.
- `sample_next_token`: Temperature scaling, top-k and top-p (nucleus) filtering, repetition penalty support in the generation loop, safe handling of non-finite logits, and isolated seeded sampling via `torch.Generator`.
- `benchmark_literary_generation`: Runs the fixed M3.6 literary prompt suite and returns lexical diversity / repetition metrics.
- `load_model_for_generation`: Loads a trained Transformer checkpoint via `novellm.training.checkpoint.load_transformer_checkpoint`, resolves the target device, and returns a `NovelLM` instance in evaluation mode.
- `generate_text`: Encodes the prompt, runs autoregressive decoding under `torch.no_grad()`, respects `max_seq_len` via a sliding context window, masks padding tokens, optionally stops on `<|eos|>`, and restores the model's previous training/eval mode.

## CLI Usage

```bash
python -m novellm transformer generate \
  --checkpoint /path/to/checkpoint.pt \
  --tokenizer /path/to/tokenizer.json \
  --prompt "The rain had not stopped for three days." \
  --max-new-tokens 200 \
  --temperature 0.8 \
  --seed 42 \
  --device auto \
  --literary-sampling \
  --continuation-only
```

Use `--literary-sampling` when validation loss is still above ~4.5; omit it once the model is better trained. Drop `--continuation-only` if you want the prompt echoed on stdout.

You can also read the prompt from a file (`--prompt-file /path/to/prompt.txt`) and save the generated text to a file (`--output /path/to/output.txt`).

> **Note:** Save generated output files outside the Git repository, or in an ignored directory.

## Parameters

- `--checkpoint`: Path to a trained NovelLM Transformer checkpoint (`.pt`).
- `--tokenizer`: Path to the matching serialized tokenizer (`.json`). Its vocabulary size must match the checkpoint's `vocab_size`.
- `--prompt` / `--prompt-file`: Mutually exclusive input prompt.
- `--max-new-tokens`: Maximum number of new tokens to generate (default: `100`, `0` returns only the prompt).
- `--temperature`: Sampling temperature (`>= 0.0`, default: `1.0`). `0.0` triggers greedy decoding.
- `--top-k`: Top-k filtering (`0` disables top-k filtering, default: `0`).
- `--top-p`: Nucleus sampling cutoff in `(0, 1]` (`1.0` disables, default: `1.0`).
- `--repetition-penalty`: Down-weight logits for tokens already in the context window (`1.0` disables, default: `1.0`). Values around `1.1`–`1.2` often reduce short repeated punctuation loops on small models.
- `--seed`: Optional non-negative integer seed for reproducible sampling.
- `--continuation-only`: Print or write only the generated continuation (omit the prompt).
- `--literary-sampling`: Shorthand for `--top-p 0.92 --repetition-penalty 1.12`, `--top-k 40` when top-k was left at `0`, `--no-repeat-ngram-size 3` and `--min-new-tokens 8` when those were left at `0`. Recommended for checkpoints whose best validation loss is still above ~4.5.
- `--min-new-tokens`: Suppress EOS until at least this many tokens are generated (default `0`).
- `--no-repeat-ngram-size`: Ban tokens that would repeat an existing n-gram in the context (default `0`, disabled).
- `--no-utf8-byte-mask`: Allow byte tokens that would break UTF-8 decoding (masking is on by default for byte/BPE tokenizers).
- `--quiet`: Suppress stderr metadata (`# checkpoint …`, `# hint …`, token counts).
- `--greedy`: Force greedy (`argmax`) decoding regardless of temperature.
- `--no-stop-on-eos`: Continue generating up to `max_new_tokens` even if `<|eos|>` is sampled.
- `--device`: Target device (`auto`, `cpu`, `mps`, or `cuda`). Resolved using NovelLM's device-resolution logic.
- `--output`: Optional file path to write the generated text (UTF-8).

## Literary benchmark

Compare checkpoints on the same five literary prompts without hand-picking prose each time:

```bash
python -m novellm transformer benchmark-generation \
  --checkpoint /path/to/checkpoint.pt \
  --tokenizer /path/to/tokenizer.json \
  --max-new-tokens 200 \
  --temperature 0.8 \
  --top-k 40 \
  --top-p 0.92 \
  --repetition-penalty 1.12 \
  --seed 42 \
  --device auto
```

The JSON report includes per-prompt continuations, surface metrics (`distinct_1`, `repeated_3gram_rate`, …), and checkpoint validation-loss metadata when present.

For weak checkpoints (high validation loss), prefer `--top-p` with a modest `--repetition-penalty` over temperature sampling alone; incoherent output usually means the model needs more training, not a generation bug.

The `transformer generate` command prints checkpoint validation loss and token counts on **stderr** so stdout stays copy-pasteable prose. Pass `--quiet` to suppress those lines.

### Diagnosing a checkpoint on one prompt

```bash
python scripts/diagnose_checkpoint_predictions.py \
  --checkpoint /path/to/best.pt \
  --tokenizer /path/to/tokenizer.json \
  --device mps \
  --greedy-steps 50
```

The report shows the next-token distribution after your prompt, a greedy rollout, and where repetition or malformed UTF-8 appears. A common pattern on under-trained BPE models is a confident but wrong first continuation token after an awkward final merge (for example a prompt ending in `sea.` encoded as byte tokens `se` + `a.`).

## Context-Window & Model Limitations

- **Finite Context Window:** NovelLM has a fixed `max_seq_len` (defined in the checkpoint's `model_config`). If the encoded prompt exceeds `max_seq_len`, only the most recent `max_seq_len` tokens are fed to the model, and `prompt_truncated=True` is reported. As generation proceeds, the sliding window always keeps at most the last `max_seq_len` tokens.
- **No Long-Range Memory:** The model does not have access to anything outside its `max_seq_len` window.
- **Untrained / Randomly Initialized Models:** Generation capability does not mean the model has learned literary writing. A randomly initialized or undertrained model will produce incoherent text or invalid UTF-8 byte sequences (which `ByteTokenizer.decode()` rejects strictly).
