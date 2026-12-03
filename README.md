# NovelLM

NovelLM is an educational project to build a language model from random initialization, with the long-term goal of generating original English novels. It will use a custom tokenizer, decoder-only Transformer, training pipeline, and evaluation tools. It will not use pretrained models, pretrained weights, external LLM APIs, or Hugging Face Transformers as a model implementation.

## Current milestone: M1.1 — corpus and character vocabulary

M0 verified the Python development environment, Apple Silicon MPS availability, and a tiny native PyTorch training loop. M1.1 adds a small synthetic sample corpus, UTF-8 corpus loading, and deterministic character vocabulary construction with encoding and decoding. **There is not yet an M1 language model.**

## Hardware and software

- Python 3.9 or newer; local M0 verification used Python 3.11.18.
- PyTorch 2.6.0 and pytest 8.3.5 (see `requirements.txt`).
- Apple Silicon and macOS 12.3 or newer for MPS. CPU-only operation is supported for development and tests.
- An M1 Mac with 8 GB unified memory can run M0 checks. Later training workloads will need carefully sized batches and context lengths.

MPS support depends on both the macOS version and the installed PyTorch build. Some PyTorch operators and features may not be implemented or may behave differently on MPS than CPU. The verification scripts report MPS failures directly and never substitute CPU execution for an MPS check. For unsupported operations, consult the PyTorch MPS documentation and consider a deliberate CPU run.

## Setup

From the project root, create and activate a local virtual environment:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Use an Apple Silicon Python build to get the native arm64 PyTorch wheel and MPS support. The project keeps dependencies minimal: PyTorch for tensor/training operations and pytest for tests.

## Verification

```sh
python -m scripts.check_environment
python -m scripts.test_training
python -m pytest
python -m compileall -q scripts tests
```

The environment check reports Python, PyTorch, platform, architecture, MPS build/availability, CPU tensor operations, and a separate MPS matrix-multiply/loss/backward/gradient/synchronization result. The training smoke test explicitly selects MPS when it is available and otherwise uses CPU, and reports the selected device.

### M0 verification record

The following results were supplied from manual execution on the local Apple Silicon Mac:

- `python -m scripts.check_environment` — Python 3.11.18, PyTorch 2.6.0, macOS arm64; MPS was built into PyTorch and available. CPU tensor and gradient verification passed. MPS matrix multiplication, loss calculation, backward propagation, finite-gradient checks, and synchronization passed.
- `python -m scripts.test_training` — passed on MPS for 5 steps. Losses: `1.418376`, `1.344725`, `1.276317`, `1.212944`, `1.154234`.

The supplied automated test results for `python -m pytest -v` were **11 passed, 3 skipped, 0 failed** in 1.32 seconds. The three skips cover conditional tests for unavailable MPS; they were skipped because those unavailable-MPS conditions did not apply on the verified host. These results document M0 only and do not verify a NovelLM language model or later training workloads.

M0 required no dataset or model weights. M1.1 includes only the original synthetic text in `data/sample/`; no external corpus, copyrighted book, model weights, or virtual environment is committed. Checkpoints and experiments remain for later milestones.
