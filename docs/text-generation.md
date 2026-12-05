# NovelLM Text Generation (M3.5)

This document describes how to load a trained NovelLM Transformer checkpoint and matching tokenizer to generate English text autoregressively.

## Overview

NovelLM's generation module (`novellm/generation/`) provides:

- `GenerationConfig`: Validated configuration for `max_new_tokens`, `temperature`, `top_k`, `seed`, `greedy`, and `stop_on_eos`.
- `sample_next_token`: Temperature scaling, top-k filtering, safe handling of non-finite logits, and isolated seeded sampling via `torch.Generator`.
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
  --top-k 40 \
  --seed 42 \
  --device auto
```

You can also read the prompt from a file (`--prompt-file /path/to/prompt.txt`) and save the generated text to a file (`--output /path/to/output.txt`).

> **Note:** Save generated output files outside the Git repository, or in an ignored directory.

## Parameters

- `--checkpoint`: Path to a trained NovelLM Transformer checkpoint (`.pt`).
- `--tokenizer`: Path to the matching serialized tokenizer (`.json`). Its vocabulary size must match the checkpoint's `vocab_size`.
- `--prompt` / `--prompt-file`: Mutually exclusive input prompt.
- `--max-new-tokens`: Maximum number of new tokens to generate (default: `100`, `0` returns only the prompt).
- `--temperature`: Sampling temperature (`>= 0.0`, default: `1.0`). `0.0` triggers greedy decoding.
- `--top-k`: Top-k filtering (`0` disables top-k filtering, default: `0`).
- `--seed`: Optional non-negative integer seed for reproducible sampling.
- `--greedy`: Force greedy (`argmax`) decoding regardless of temperature.
- `--no-stop-on-eos`: Continue generating up to `max_new_tokens` even if `<|eos|>` is sampled.
- `--device`: Target device (`auto`, `cpu`, `mps`, or `cuda`). Resolved using NovelLM's device-resolution logic.
- `--output`: Optional file path to write the generated text (UTF-8).

## Context-Window & Model Limitations

- **Finite Context Window:** NovelLM has a fixed `max_seq_len` (defined in the checkpoint's `model_config`). If the encoded prompt exceeds `max_seq_len`, only the most recent `max_seq_len` tokens are fed to the model, and `prompt_truncated=True` is reported. As generation proceeds, the sliding window always keeps at most the last `max_seq_len` tokens.
- **No Long-Range Memory:** The model does not have access to anything outside its `max_seq_len` window.
- **Untrained / Randomly Initialized Models:** Generation capability does not mean the model has learned literary writing. A randomly initialized or undertrained model will produce incoherent text or invalid UTF-8 byte sequences (which `ByteTokenizer.decode()` rejects strictly).
