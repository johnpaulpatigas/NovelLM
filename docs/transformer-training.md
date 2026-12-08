# M3.4: Transformer Training Infrastructure and Reproducibility

M3.4 adds a reusable, reproducible training and validation engine for `NovelLM` (`novellm/model/language_model.py`). It trains and validates on M3.1 `PreparedTokenDataset` and `dataset_batches()` interfaces without modifying the tokenizer, dataset format, or model dimensions.

## Architecture

- **Configuration & Reproducibility** (`novellm/training/transformer_config.py`, `novellm/training/reproducibility.py`):
  - `TransformerTrainingConfig` validates epoch count, batch size, learning rate, weight decay, AdamW betas and epsilon, gradient clipping threshold, gradient accumulation steps, warmup steps, decay strategy (`cosine`), seed, device selection (`auto`, `cpu`, `mps`), checkpoint interval, and logging interval.
  - `resolve_device()` selects `mps` when `auto` is requested and MPS is available, otherwise `cpu`. Explicit `mps` raises an error if MPS is unavailable.
  - `seed_everything()` seeds Python `random`, NumPy, PyTorch CPU, and PyTorch MPS (when available).
- **Optimizer & Scheduler** (`novellm/training/optimizer.py`, `novellm/training/scheduler.py`):
  - `build_adamw_optimizer()` deduplicates parameters by `id(param)` so tied token embedding and vocabulary projection weights are never registered twice.
  - `WarmupCosineScheduler` implements linear warmup (including `warmup_steps=0`) followed by cosine decay, stepped per **optimizer update** (not raw batch count), with serializable `state_dict()` / `load_state_dict()`.
- **Training & Validation Engine** (`novellm/training/transformer_engine.py`):
  - `train_transformer()` consumes `dataset_batches()`, converts `TokenBatch` via `to_tensors()`, passes `input_ids` and `attention_mask` to `NovelLM`, and computes loss against `target_ids` and `loss_mask` using `compute_causal_lm_loss()`.
  - **Gradient Accumulation**: Effective batch size is `batch_size * gradient_accumulation_steps`. Gradients are normalized by the total valid target tokens across the accumulation group, and the final incomplete accumulation group is retained and normalized by its actual valid token count.
  - **Safety**: Non-finite losses or gradients are detected before optimizer updates; gradients are clipped after accumulation and before `optimizer.step()`.
  - **Validation**: `validate_transformer()` runs under `torch.no_grad()` in `eval()` mode, aggregates loss by valid target-token count, and restores the model's previous training/eval mode afterward.
  - **Metrics & Logging**: Tracks training/validation loss, safe perplexity (reporting non-representable/overflow cases cleanly), valid target-token count, optimizer update count, learning rate, gradient norm, and durations. Writes structured JSON Lines logs without raw novel text.
- **Atomic Checkpointing & Resume** (`novellm/training/checkpoint.py`):
  - `save_transformer_checkpoint()` writes atomically via a temporary file + `os.replace()`.
  - Stores model, optimizer, scheduler, config, epoch, batch/update progress, best validation loss, Python/NumPy/PyTorch CPU/MPS RNG states, model config, dataset identity/hashes, and tokenizer identity/hash (never raw novel text).
  - `load_transformer_checkpoint()` validates structure, model config, dataset, and tokenizer compatibility, and supports loading MPS-created checkpoints onto CPU.
  - Resume continues from the exact saved mid-epoch or epoch boundary without repeating completed optimizer updates.
- **CLI Integration** (`novellm/__main__.py`):
  - `novellm transformer train`
  - `novellm transformer resume`
  - `novellm transformer evaluate`
  - `novellm transformer inspect-config`
  - `novellm transformer inspect-checkpoint`
  - `novellm transformer probe-mps`
- **Apple Silicon throughput** (`novellm/training/mps_profile.py`, `novellm/dataset/tensor_cache.py`):
  - On MPS, the engine pre-materializes padded CPU tensor caches and avoids per-step tuple collation.
  - `--mps-optimize` probes GPU memory, picks a larger micro-batch, and adjusts gradient accumulation to preserve the target effective batch size (default **112** windows per optimizer update).
  - Resume may change `batch_size` / `gradient_accumulation_steps` only when `batches_in_epoch == 0` (epoch boundary).

### Continuing after a finished run

When validation loss is still decreasing at the end of the configured epoch count,
resume from `latest.pt` or `best.pt` with a **larger** `--epochs`. The engine
extends the cosine schedule to the new total optimizer-step count and continues
from the end of the previous schedule (learning rate may rise slightly from the
previous floor). All other schedule hyperparameters must match the checkpoint.

## Padding and Tied-Weight Policy

`NovelLM` uses `padding_idx` on the token embedding and ties the token embedding and vocabulary projection weights by default. The M3.4 training engine intentionally **does not** re-zero the padding row after optimizer updates:
- Padding positions are already excluded structurally by the attention key mask and the target `loss_mask`.
- Silently mutating one row of a tied weight after `optimizer.step()` would make AdamW's moment buffers inconsistent with the parameter tensor.
- The weight tie itself is never broken.

## Reproducibility Limitations

- Deterministic execution is verified on CPU under fixed seeds (`seed_everything()`).
- Exact bitwise reproducibility is not guaranteed across different PyTorch versions, CPU vs. MPS backends, or different hardware architectures.

## Synthetic Verification & MPS Status

- **CPU Verification**: All 10 CPU tests in `tests/test_transformer_training_engine.py` pass, covering forward/backward, loss decrease on a learnable synthetic dataset, validation invariance, gradient accumulation equivalence and incomplete final groups, non-finite loss/gradient detection, warmup+cosine schedule, atomic checkpointing, mid-epoch deterministic resume equivalence, and safe perplexity.
- **MPS Verification**: MPS was unavailable in the verification environment (`torch.backends.mps.is_available() == False`), so `test_optional_mps_training_and_cpu_checkpoint_portability` was skipped. To verify MPS locally on Apple Silicon:
  ```bash
  .venv/bin/python -m pytest tests/test_transformer_training_engine.py -k mps -v
  ```
