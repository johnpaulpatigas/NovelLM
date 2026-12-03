# NovelLM

NovelLM is an educational project to build a language model from random initialization, with the long-term goal of generating original English novels. It will use a custom tokenizer, decoder-only Transformer, training pipeline, and evaluation tools. It will not use pretrained models, pretrained weights, external LLM APIs, or Hugging Face Transformers as a model implementation.

## Current milestone: M1.2 — statistical character bigram

M0 verified the Python development environment, Apple Silicon MPS availability, and a tiny native PyTorch training loop. M1.1 added a small synthetic sample corpus and character vocabulary. M1.2 adds a statistical character bigram baseline that samples from observed next-character frequencies. It does not use PyTorch or a neural network. There is not yet a neural language model.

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

## M1.2: Statistical character bigram

A **bigram** is a pair of adjacent characters. The model counts a transition from each character to the character immediately after it. For `hello`, the observed transitions are `h → e`, `e → l`, `l → l`, and `l → o`. The `l` row therefore has two outgoing observations: one to `l` and one to `o`, each with probability 1/2. The other observed rows each have one outgoing transition with probability 1.

The transition-count matrix uses current characters as rows and next characters as columns. For example, `counts['l']['o']` stores how often `o` follows `l`. Each row is normalized by its outgoing count to form conditional probabilities. Rows without outgoing observations contain zeros when smoothing is zero. With additive smoothing α, the model adds α to every next-character count before normalization: unseen transitions receive nonzero probability, and a row with no observations becomes uniform when α is positive.

For `hello`, the observed `h → e` and `e → l` transitions each have probability 1. The `l` row has counts `l → l: 1` and `l → o: 1`, so those two probabilities are each 0.5. The `o` row has no outgoing transition and remains all zeros without smoothing.

Generation starts with a supplied character and repeatedly samples a next character from its row, appends that character, then uses it as the next current character. A dedicated seeded random generator makes repeated calls reproducible. Temperature adjusts how concentrated the sampling distribution is; 1.0 uses the estimated probabilities directly. At zero smoothing, generation stops if it reaches a character with no observed outgoing transition.

When `fit` receives one string, newline characters between paragraphs remain part of that document and their adjacent transitions are counted. When it receives multiple strings, each string is treated as a separate document, and no transition is added between documents. This avoids synthetic end-to-start pairs.

Run the standard-library CLI from the project root:

```sh
python -m novellm train-bigram
python -m novellm inspect-bigram --character l --show counts
python -m novellm inspect-bigram --character l --show probabilities
python -m novellm generate-bigram --start h --length 200 --seed 42 --temperature 1.0
```

Each CLI command fits the model anew from the bundled sample corpus; it does not save a model artifact. This baseline is CPU-only because it performs table counting and Python random sampling; there is no device option. It learns local character transitions, not meaningful long-range context. It cannot understand words, grammar, plot, or characters, and it has no literary writing ability.

### M1.2 sample run

On the bundled 511-character sample corpus, the vocabulary contains 35 characters and the model observes 510 adjacent transitions. With default zero smoothing, the `l` row has counts `d: 1`, `e: 6`, `i: 3`, `o: 3`, and `u: 1`, giving probabilities `1/14`, `6/14`, `3/14`, `3/14`, and `1/14` respectively.

The following is the actual 200-character output from `python -m novellm generate-bigram --start h --length 200 --seed 42 --temperature 1.0` (default smoothing is zero):

```text
he casst id m blilit the wha thendsedeeras ca cad he cree s hthemppe f, woghethe oflomey a aron hthtr ssmef instan trara thed gatrogatt ldat lilon oof,"I n che bef,"I ck athene amed. wainle k.

Thon w
```

This output has local character-like fragments but broken spacing, words, and punctuation, illustrating the model's lack of grammar and longer context.
