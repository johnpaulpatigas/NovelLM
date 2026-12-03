# NovelLM

NovelLM is an educational project to build a language model from random initialization, with the long-term goal of generating original English novels. It will use a custom tokenizer, decoder-only Transformer, training pipeline, and evaluation tools. It will not use pretrained models, pretrained weights, external LLM APIs, or Hugging Face Transformers as a model implementation.

## Current milestone: M1.4 — neural bigram training engine

M0 verified the Python development environment, Apple Silicon MPS availability, and a tiny native PyTorch training loop. M1.1 added a small synthetic sample corpus and character vocabulary. M1.2 added a statistical character bigram. M1.3 added a neural character bigram with a 64-dimensional embedding and a linear output projection. M1.4 adds deterministic splitting, mini-batch optimization, validation, scheduling, and checkpoint resume. Both bigrams use only one character of context. There is no Transformer or longer-context model.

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

## M1.3: Neural character bigram

The neural model uses the existing character vocabulary and the same next-character pairs. Its architecture is:

```text
character ID → embedding lookup → linear projection → logits → next-character prediction
```

Each **parameter** is a trainable numeric value. The embedding table has one 64-number vector for each vocabulary character. Looking up an input ID selects its vector. During training, the model adjusts those vectors so characters with similar next-character behavior can develop useful representations. The linear projection maps the selected vector to one score per possible next character.

Those scores are **logits**, not probabilities. Returning logits lets PyTorch's cross-entropy apply its numerically stable log-softmax calculation as part of the loss. Softmax exponentiates and normalizes logits into probabilities that sum to one; generation uses those probabilities to sample the next character.

**Cross-entropy** compares the predicted distribution with the target character ID. It is lower when the correct next character receives more probability. Backpropagation applies the chain rule through cross-entropy, the linear projection, and the embedding lookup to calculate each parameter's gradient. AdamW uses those gradients to update the parameters over repeated batches. The small M1.3 demonstration uses one full batch and AdamW; it is not the M1.4 training engine.

For `hello`, the training pairs are `h → e`, `e → l`, `l → l`, and `l → o`. The network sees only the current character ID for each pair. Since `l` has two different targets in these four examples, an exactly memorized one-character mapping cannot always choose the right target; cross-entropy instead learns a distribution over possible next characters.

Autoregressive generation starts with an input character ID, predicts logits, divides by temperature, applies softmax, samples one next ID with PyTorch, then feeds that ID back into the same model. A dedicated seeded PyTorch generator makes sampling repeatable for a fixed model and configuration.

### Statistical and neural bigrams

| Property | Statistical bigram (M1.2) | Neural bigram (M1.3) |
|---|---|---|
| Learning method | Count observed transitions | Gradient descent on cross-entropy |
| Parameters | Conditional probability table | Character embeddings and output projection |
| Training | Normalize transition frequencies | Update trainable weights with AdamW |
| Context | One character | One character |
| Long-range memory | None | None |

The neural version learns a more flexible representation of the current-to-next-character relationship, but it remains a bigram. It has no sentence understanding, plot awareness, or character memory. It cannot learn meaningful long-range structure or produce novels. The sample-corpus experiment uses only the synthetic text in `data/sample/sample.txt`; no model weights are pretrained or downloaded.

Run the small optimization and sample-corpus experiment on CPU, MPS when available, or automatic device selection:

```sh
python -m scripts.demo_neural_bigram --device auto --steps 150 --seed 17
```

Explicitly requesting MPS when it is unavailable raises an error; it never silently switches to CPU. M1.3 creates character pairs without crossing document boundaries, but does not yet add a train/validation split or full training engine; those belong to M1.4.

### M1.3 local CPU experiment

In the local CPU run (`python -m scripts.demo_neural_bigram --device cpu --steps 150 --seed 17`), the tiny cyclic sequence used 387 parameters. Its loss fell from `0.896619` to `0.000002`; parameters changed, gradients were finite, and the tiny batch was overfit. The bundled sample corpus has 511 characters, a vocabulary of 35, and 510 next-character pairs. Its 4,515-parameter model's loss fell from `3.714673` to `1.912767` over 150 full-batch updates.

The sample-corpus model generated the following actual 200 characters with seed 42, start `h`, and temperature 1.0:

```text
hen, s tcketsso t. in thairaty et blem cled herad bethe teron,"I htsa oclevetitand aind ssocrastoghe cha t.

And hira Mited ile appt tir n, whegocranole nd den so t thendetcaven meved tos hatran," th
```

This run used CPU. MPS was unavailable in that execution environment, so MPS training and generation were not run. The automated MPS tests are conditional and were skipped there.

## M1.4: Reusable training engine

### Splitting and batches

The sample corpus is divided into its three paragraphs, then whole paragraphs are shuffled with a local seeded Python random generator and assigned to training or validation. With multiple source documents, no document is divided and no pairs cross document boundaries. If only one continuous document is provided, it is split at one character boundary before pairs are created; the pair crossing that boundary is omitted. Both splits must contain at least one pair.

The character vocabulary is constructed from the split text so every character has an ID in both sets. This uses the full character inventory, but no next-character pair is shared across the split. Training pairs are shuffled by a dedicated CPU `torch.Generator`; each batch slices the current permutation and retains a final short batch instead of dropping examples. A new permutation starts at the next epoch.

### Training, validation, and scheduling

`TrainingConfig` controls steps, batch size, learning rate, AdamW weight decay, validation interval, evaluation batch limit, seed, device, validation fraction, checkpoint path, and save interval. Cosine annealing is enabled by default and uses the configured scheduler duration. Set `--scheduler none` to disable it.

Each update uses one mini-batch. Validation runs in evaluation mode with gradients disabled, averages loss weighted by the number of examples, and restores the model's prior mode. Validation does not update parameters. History records each step's training loss, learning rate, elapsed time, and validation loss when evaluated. Validation loss measures prediction error on held-out characters; it does not measure literary quality.

### Checkpoints and reproducibility

Checkpoints are written locally under `checkpoints/latest.pt` by default, a directory ignored by Git. They include model and optimizer state, optional scheduler state, ordered vocabulary, architecture and training configuration, global step, loss history, Python and PyTorch RNG state, the shuffled-batch sampler permutation and generator state, the source-split fingerprint, PyTorch version, and device. Checkpoints are written atomically and loaded with PyTorch's restricted `weights_only` loader. Loading validates vocabulary, source documents, model dimensions, sampler, and core training settings before resuming.

Python, CPU PyTorch, and available MPS RNGs are seeded. Batch shuffling has a separate saved generator. On CPU, identical data, seed, and configuration reproduce losses in the tests; resuming from a checkpoint matches uninterrupted training for the tested run. MPS kernels or backend operations may remain nondeterministic across hardware or software versions, so exact MPS reproducibility is not guaranteed.

### Commands

```sh
python -m novellm prepare-data --validation-fraction 0.1 --seed 17
python -m novellm train --steps 500 --scheduler-steps 1000 --batch-size 32 --device auto
python -m novellm evaluate --checkpoint checkpoints/latest.pt
python -m novellm resume --checkpoint checkpoints/latest.pt --steps 500
python -m novellm generate --checkpoint checkpoints/latest.pt --start "T" --length 500
```

All commands use the bundled synthetic sample paragraphs. `prepare-data` reports split sizes; it does not write a separate dataset file. `resume --steps N` performs N additional updates using the checkpoint's saved optimizer, scheduler, sampler, and random states. `generate` uses the checkpoint's embedded vocabulary.

### M1.4 CPU verification experiment

The executed experiment used Python 3.11.18 and PyTorch 2.6.0 on CPU. Its configuration was 20 initial steps followed by 5 resumed steps, batch size 16, learning rate 0.02, weight decay 0.01, validation every 5 steps, seed 17, validation fraction 0.2, cosine scheduler duration 30, and checkpoint saves every 10 steps. The three paragraphs produced 348 training pairs and 156 validation pairs from the 511-character corpus and 35-character vocabulary.

Initial training loss was `3.715103`; after 20 steps it was `2.434697`, with validation loss `2.738249`. The scheduler changed the learning rate from `0.02` to `0.005` at step 20. The checkpoint loaded successfully and resumed through step 25; the learning rate then was approximately `0.001339746`, training loss `2.392010`, and validation loss `2.709084`.

The resumed model generated this 80-character sample with seed 42, start `h`, and temperature 1.0:

```text
heogISa cfd sso t. an thed atte t "he  clyk hedcbibsthe te ssthed tsatoc gvRte n
```

This experiment ran on CPU. The same 20-step configuration also ran on Apple MPS in the current environment: initial training loss `3.715103`, final training loss `2.434697`, and validation loss `2.738249`, all finite. MPS and CPU losses can differ in the last digits because their kernels differ. The full automated suite reported **105 passed, 5 skipped**; the five skips are tests that run only when MPS is unavailable. Exact MPS reproducibility across hardware or software versions is still not guaranteed.
