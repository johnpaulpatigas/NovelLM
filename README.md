# NovelLM

NovelLM is an educational project to build a language model from random initialization, with the long-term goal of generating original English novels. It will use a custom tokenizer, decoder-only Transformer, training pipeline, and evaluation tools. It will not use pretrained models, pretrained weights, external LLM APIs, or Hugging Face Transformers as a model implementation.

## Current milestone: M3.4 — Transformer training infrastructure and reproducibility

M0 verified the Python development environment, Apple Silicon MPS availability, and a tiny native PyTorch training loop. M1.1 added a small synthetic sample corpus and character vocabulary. M1.2 added a statistical character bigram. M1.3 added a neural character bigram with a 64-dimensional embedding and a linear output projection. M1.4 added deterministic splitting, mini-batch optimization, validation, scheduling, and checkpoint resume. M1.5 added a shared-data evaluation framework, JSON reports, and an honest comparison of the two bigram baselines. M2.1 added the English literary byte-tokenizer foundation. M2.2 added local EPUB ingestion, structure-preserving extraction, validation, statistics, and an external corpus workflow. M2.3 added deterministic byte-level BPE merge learning. M2.4 added book-level held-out tokenizer evaluation and long-input benchmarks. M3.1 adds deterministic, provenance-preserving token datasets and causal language-model batching. M3.2 adds the decoder-only Transformer building blocks: embeddings, causal multi-head attention, feed-forward layers, layer normalization, and a Pre-LN block. M3.3 assembles those blocks into a complete, randomly initialized decoder-only language model with a final LayerNorm, a tied vocabulary projection, mask propagation, a masked causal loss helper, and parameter inspection. M3.4 adds the attention backward NaN fix, reproducible Transformer training configuration, AdamW + warmup-cosine scheduling, token-weighted training and validation with gradient accumulation, atomic checkpointing and deterministic mid-epoch resume, and `novellm transformer` CLI commands. The model has not yet been trained on the literary corpus, and there is no generation interface.

M2.1 establishes the tokenizer foundation for the future BPE tokenizer. It provides a complete UTF-8 byte tokenizer, all 256 byte values as stable base tokens, four reserved special tokens, deterministic token/ID mappings, versioned JSON serialization with integrity validation, original synthetic literary fixtures, and inspection commands. Encoding and decoding preserve English text exactly, including curly quotation marks, typographic apostrophes, em dashes, ellipses, whitespace, and paragraph boundaries. **M2.1 does not learn or apply BPE merges**, does not add subword compression, and does not change the M1 character models. The tokenizer design is documented in [`docs/tokenizer.md`](docs/tokenizer.md).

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
python -m compileall -q novellm scripts tests
python -m novellm tokenizer-info
python -m novellm tokenizer-encode "She couldn't believe it."
python -m novellm tokenizer-decode 83 104 101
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

This experiment ran on CPU. The same 20-step configuration also ran on Apple MPS in the current environment: initial training loss `3.715103`, final training loss `2.434697`, and validation loss `2.738249`, all finite. MPS and CPU losses can differ in the last digits because their kernels differ. Exact MPS reproducibility across hardware or software versions is still not guaranteed.

## M1.5: Baseline evaluation and model comparison

### Why this milestone exists

A model comparison is only useful if both models see exactly the same data and are measured with the same units. M1.5 establishes that shared baseline before any longer-context architecture is attempted. It does not change either model, and it does not train on the user's book files. The bundled synthetic corpus remains a pipeline test dataset, not a literary-quality benchmark.

### Shared dataset and split

The comparison reuses `prepare_character_data` from M1.4. For the bundled sample, the three paragraphs are kept as separate documents. With seed `17` and validation fraction `0.1`, the split contains:

| Statistic | Value |
|---|---:|
| Training documents | 2 |
| Validation documents | 1 |
| Training characters | 350 |
| Validation characters | 157 |
| Training pairs | 348 |
| Validation pairs | 156 |
| Vocabulary size | 35 |

The statistical and neural models receive the same ordered vocabulary and the same validation pairs. No input-target pair crosses a document edge or the train/validation boundary. The JSON report records a hash of the training pairs, a hash of the validation pairs, the source-document hash, and the vocabulary hash so a comparison can be checked later.

### Metrics

- **Negative log-likelihood (NLL):** for one validation pair, `-ln p(target | input)`. Lower is better.
- **Cross-entropy:** the mean NLL over validation pairs. M1.5 uses natural logarithms.
- **Perplexity:** `exp(cross-entropy)`. Lower means the model assigns more probability to the observed next characters. It is not a measure of storytelling, grammar, or narrative quality.
- **Top-1 accuracy:** the fraction of validation pairs for which the highest-probability next character is the target.

A zero-probability validation pair makes cross-entropy and perplexity mathematically undefined. The evaluation code does not silently drop such pairs: it reports how many were unscorable, sets the affected aggregate metrics to `null`, and explains why. Accuracy is still reported when a top-1 prediction exists.

### Statistical baseline

The statistical model is fitted only on training documents. The existing additive-smoothing probability estimate is unchanged. For the comparison, the fitted model receives the shared 35-character vocabulary so validation characters have the same IDs in both models.

Smoothing `0.1` is used in the reported run. Positive smoothing gives every transition nonzero probability, including transitions never observed in training. With zero smoothing on this split, 27 of the 156 validation pairs would have zero probability; cross-entropy and perplexity would then be reported as undefined rather than computed from a filtered subset.

The statistical model's parameter count is reported as `vocabulary_size ** 2` = `1225`, one conditional-probability cell for every input/output character pair. Most cells are zero or unobserved. This count is not directly comparable to the neural model's parameter count.

### Neural baseline

The neural model is the unchanged M1.3 architecture: a 64-dimensional character embedding followed by a linear output projection. It is trained with the M1.4 mini-batch engine on the same training documents. Validation pairs are evaluated in evaluation mode with gradient calculation disabled. The final metrics are computed from the saved checkpoint, not from a separate in-memory copy.

The reported neural configuration was 500 steps, batch size 32, learning rate `0.01`, weight decay `0.01`, cosine scheduling over 500 steps, validation every 25 steps, seed 17, and CPU execution. The model has 4,515 parameters.

### Commands

Run the full comparison and write the default report under `evaluation/reports/`:

```sh
python -m novellm compare-bigrams \
  --steps 500 --batch-size 32 --lr 0.01 --weight-decay 0.01 \
  --validation-interval 25 --scheduler cosine --scheduler-steps 500 \
  --validation-fraction 0.1 --seed 17 --device cpu \
  --smoothing 0.1 --generation-start T --generation-length 200 \
  --generation-seed 42 --temperature 1.0
```

Evaluate an existing neural checkpoint instead of training a new one:

```sh
python -m novellm compare-bigrams \
  --checkpoint checkpoints/evaluation/latest.pt \
  --device cpu --report evaluation/reports/checkpoint-comparison.json
```

Use `--dataset path/to/text.txt` to replace the bundled sample. Blank-line paragraphs in that file are treated as separate documents. The default report path is `evaluation/reports/<evaluation-id>.json`. Reports and checkpoints are ignored by Git.

### Report structure

The report is strict JSON and includes the evaluation ID, UTC timestamp, dataset identity and statistics, vocabulary metadata, split configuration, seed, both model configurations, training configuration, metrics, generation configuration and samples, runtimes, hardware/software information, and limitations:

```json
{
  "schema_version": 1,
  "evaluation_id": "eval-...",
  "timestamp_utc": "2026-...",
  "dataset": {
    "path": "data/sample/sample.txt",
    "source_sha256": "...",
    "document_sha256": "...",
    "statistics": {"training_pairs": 348, "validation_pairs": 156, "vocabulary_size": 35},
    "vocabulary": {"size": 35, "characters": ["..."], "sha256": "..."}
  },
  "split": {"validation_fraction": 0.1, "seed": 17, "strategy": "..."},
  "statistical_model": {"smoothing": 0.1, "parameter_count": 1225},
  "neural_model": {"embedding_dim": 64, "parameter_count": 4515, "checkpoint": "..."},
  "training_configuration": {"steps": 500, "batch_size": 32, "...": "..."},
  "evaluation_metric_units": "natural logarithms over next-character examples",
  "metrics": {
    "statistical_bigram": {"cross_entropy": 2.581037, "perplexity": 13.210836, "accuracy": 0.326923},
    "neural_bigram": {"cross_entropy": 2.760357, "perplexity": 15.805480, "accuracy": 0.307692}
  },
  "generation": {"configuration": {"start_character": "T", "seed": 42}, "statistical_bigram": {"text": "..."}, "neural_bigram": {"text": "..."}},
  "runtime_seconds": {"statistical_training": 0.000167, "neural_training": 0.138366},
  "hardware": {"selected_device": "cpu", "torch_version": "2.6.0", "...": "..."},
  "limitations": ["..."]
}
```

### CPU comparison result

The executed CPU run produced the following side-by-side result:

| Metric | Statistical bigram | Neural bigram |
|---|---:|---:|
| Validation cross-entropy | **2.581037** | 2.760357 |
| Validation perplexity | **13.210836** | 15.805480 |
| Validation top-1 accuracy | **0.326923** | 0.307692 |
| Validation examples | 156 | 156 |
| Training data | 348 pairs | 348 pairs |
| Parameter count | 1225 transition cells | 4515 trained parameters |
| Training time | 0.000167 s | 0.138366 s |
| Evaluation time | 0.001257 s | 0.002205 s |

On this single split, the smoothed statistical model assigns higher probability to the held-out characters and has slightly higher top-1 accuracy. The neural model's extra parameters do not provide an advantage here. The difference is small relative to the number of validation examples, is measured on one tiny synthetic split, and has not been tested for statistical significance. It would be dishonest to conclude from this run that the statistical model is generally superior, or that the neural architecture is worse as a design.

### Generation comparison

Both samples below used start `T`, requested length 200, seed 42, and temperature 1.0 on the CPU run.

Statistical bigram:

```text
To casst iARf bon qu
rof wa athiravedinpoo cb. ad. hadson s hved.irI gadstcleuigan,Ite wha aroiThyRwo ssighameyran traraMkded
T trof ts m toand thanhahwled cghca s tr cle therocThedRmwFgetSFile thon y
```

Neural bigram:

```text
Toogas tcketsso t. in thatcatteet "I m cld thetck bethe terond si tsa oclevetiled t Fr. ssocrastoghe clo t.
ed "I hira heted ile amis toSqun whegocranolelid sey so t cans qundsteron. at ts hatran," th
```

Both models preserve spaces, punctuation, and local character sequences to some degree. Both also produce broken words and lose any apparent sentence-level plan. The statistical sample repeats learned fragments more abruptly; the neural sample contains longer word-like stretches such as `tcketsso`, `thetck`, and `whegocranolelid`. These are observations from one deterministic sample, not evidence that either model understands English or narrative. Neither bigram has access to meaningful long-range context.

### MPS verification

The same comparison configuration also ran with `--device mps` on Apple MPS. Statistical metrics were identical. Neural metrics were:

- Cross-entropy: `2.760356848` (CPU: `2.760356726`)
- Perplexity: `15.805482097` (CPU: `15.805480162`)
- Accuracy: `0.307692` (same)

The generated MPS text differed from the CPU text because MPS kernels and random-number behavior are not guaranteed to reproduce CPU results exactly. Training took approximately 5.33 s on MPS versus 0.14 s on CPU in this environment; the tiny model is faster to launch and run on CPU here. These timings are indicative only.

### Verification

- Full suite: **125 passed, 5 skipped**. The skipped tests are conditional tests that run only when MPS is unavailable.
- Python compilation passed.
- `git diff --check` passed.
- CPU comparison, checkpoint loading, and report generation passed.
- MPS comparison passed.

### Limitations and implications for future work

- The corpus has 511 characters and 35 unique characters. It can test plumbing and detect gross implementation errors, but it cannot support a claim about literary modeling.
- The validation set has only 156 next-character examples. Small loss differences are noisy.
- Both models condition on exactly one previous character. Perplexity cannot reveal whether a model would maintain plot, character, or style over a novel.
- The statistical model's transition table and the neural model's learned weights count different things. Raw parameter counts are not quality scores.
- Future architecture work should use larger, clearly licensed evaluation text, multiple deterministic splits, and confidence intervals or repeated runs before claiming an improvement. M1.5 stops at establishing the baseline; it does not begin tokenizer or Transformer work.

## M2.1: English literary byte tokenizer foundations

M2.1 introduces `novellm/tokenizer/` with a byte-level foundation for the future custom BPE tokenizer. It is not a BPE tokenizer yet: no merges are learned, no subword compression occurs, and the existing character-level bigram models and their M1.5 evaluation results are unchanged. The full design rationale and format details are in [`docs/tokenizer.md`](docs/tokenizer.md).

### Vocabulary and ID policy

- IDs `0`-`255` are the 256 UTF-8 byte values. Byte value `b` always maps to ID `b`.
- IDs `256`-`259` are reserved special tokens: `<|pad|>`, `<|bos|>`, `<|eos|>`, and `<|sep|>`.
- IDs `260` onward are reserved for learned BPE merge tokens in a later tokenizer milestone.
- The M2.1 vocabulary size is 260: 256 base byte tokens plus 4 special tokens.
- There is no `<|unk|>` token because byte-level encoding represents every valid UTF-8 string. No special token is added without a defined future use.

`encode(text)` converts text to strict UTF-8 bytes and returns byte IDs. It never interprets literal strings such as `<|bos|>` as special tokens. `encode_special(...)` is the explicit path for reserved IDs, and `decode(..., include_special=True)` is the explicit path for rendering them. Ordinary `decode` rejects special IDs so the two decoding modes cannot be confused.

### Exact text preservation

The tokenizer performs no normalization. It preserves capitalization, spelling, punctuation style, spaces, tabs, newlines, blank lines, chapter headings, scene breaks, and paragraph boundaries exactly. Curly quotation marks, curly apostrophes, em dashes, en dashes, ellipses, non-breaking spaces, and other Unicode typography round-trip as their exact UTF-8 bytes. Malformed byte sequences raise `TokenizerError` rather than being replaced with `�`.

### Serialization

`save_tokenizer` and `load_tokenizer` use a deterministic, versioned JSON format. It contains the format version, tokenizer type, base byte vocabulary, special-token definitions, an empty merge list, vocabulary size, and a SHA-256 integrity digest. Loading rejects malformed JSON, unsupported versions or tokenizer types, incompatible metadata, duplicate keys, duplicate or non-contiguous special IDs, duplicate special-token strings, corrupted integrity digests, vocabulary-size mismatches, and non-empty merges. Pickle is not used, and corrupt files are never silently repaired.

### Literary fixtures and tests

Tokenizer tests use original synthetic English passages written for NovelLM. They include descriptive prose, dialogue and attribution, internal thoughts, long and short paragraphs, chapter headings, scene breaks, contractions, possessives, quotation marks, curly apostrophes, em dashes, ellipses, italic-style markers, uncommon fictional names, invented vocabulary, numbers, abbreviations, and whitespace boundaries. No passage is copied from a published novel, and no EPUB or private corpus data is used.

### Tokenizer commands

```sh
python -m novellm tokenizer-info
python -m novellm tokenizer-encode "She couldn't believe it."
python -m novellm tokenizer-decode 83 104 101
python -m novellm tokenizer-decode 257 --include-special
```

`tokenizer-info` reports the tokenizer type, vocabulary size, base byte size, special-token IDs, and the fact that zero learned BPE merges exist. `tokenizer-encode` prints the exact encoded IDs and the decoded text. `tokenizer-decode` prints the decoded text.

### What M2.1 does not do

M2.1 does not implement BPE merge learning, subword tokenization, a Transformer, or any change to the M1 bigram models. Byte sequences are therefore longer than future learned-token sequences and are not yet optimized for Transformer training throughput or context-window efficiency. A later tokenizer milestone will add deterministic BPE merge learning and measure the resulting vocabulary size and sequence-length changes on literary text.

## M2.2: Local EPUB corpus preparation

M2.2 adds `novellm/corpus/` for local EPUB ingestion. It reads the two user-provided books from `~/Developer/NovelLM-Corpus/raw/`, preserves chapter and paragraph structure, validates the result, and writes versioned JSON to the external corpus directory. No raw or processed novel text, manifest, or report is committed. The full workflow and schema are documented in [`docs/corpus.md`](docs/corpus.md).

### External workspace

```text
~/Developer/NovelLM-Corpus/
  raw/                 original .epub files, opened read-only
  processed/           one versioned JSON file per book
  metadata/books.json  corpus manifest
  reports/             validation and statistics reports
```

Override the location with `--corpus-dir PATH` or `NOVELLM_CORPUS_DIR`. The repository `.gitignore` excludes `*.epub` and `NovelLM-Corpus/`.

### Commands

```sh
python -m novellm corpus inspect
python -m novellm corpus extract --rights-declaration "User-declared original work."
python -m novellm corpus validate
python -m novellm corpus stats
python -m novellm corpus list
```

`inspect` reports EPUB metadata and structure without writing text. `extract` writes processed books atomically and refreshes the manifest. `validate` checks schema, content, source SHA-256 values, and manifest consistency. `stats` computes deterministic corpus statistics. `list` prints manifest entries. Warnings do not cause a nonzero exit; processing and validation errors return `1`, and invalid arguments return `2`.

### Preservation and safety

The extractor uses `EbookLib` for the EPUB container, spine, metadata, and TOC, and BeautifulSoup with `lxml` for XHTML text. It combines EPUB 2 heading-only chapter files with their following content, excludes cover/title/copyright/navigation/dedication/acknowledgments/back-matter pages, keeps prologues, epilogues, and titled literary front matter, preserves paragraph order and `<br>` line breaks, and records scene-break positions. It does not sentence-split, correct spelling, normalize case, rewrite punctuation, or perform BPE or model training.

Each processed book records its schema version, stable hash-derived book ID, source filename and SHA-256, metadata, provenance, chapters, paragraphs, extraction report, validation, statistics, and processing configuration. Writes are atomic. Extraction refuses to overwrite an unreadable or hash-mismatched processed file unless `--force` is supplied.

### Tests and limitations

Synthetic EPUB 2 and EPUB 3 fixtures are generated in tests from original prose; no published book text is used. The M2.2 tests cover split chapter documents, navigation-document EPUBs, structural-page exclusion, metadata, validation, statistics, manifest generation, safe replacement, and CLI exit codes. All M2.1 tokenizer code and behavior remain unchanged.


## Byte-Level BPE Tokenizer Training (M2.3)

NovelLM supports deterministic byte-level BPE merge learning on top of the M2.1 UTF-8 byte vocabulary and M2.2 processed literary corpus:

```bash
python -m novellm tokenizer-train-bpe --vocab-size 512
python -m novellm tokenizer-evaluate-bpe
```

See [docs/tokenizer.md](docs/tokenizer.md) for the BPE algorithm, boundary preservation, serialization format, and evaluation metrics.

## M3.1: Token dataset preparation and causal batching

M3.1 converts the processed literary corpus and the selected BPE-2048 tokenizer into a deterministic token dataset for the future Transformer. It preserves book, chapter, and paragraph provenance; uses independent paragraphs as the default training unit; prevents chapter or book leakage; and yields causal input/target batches with explicit padding masks. It does not train a model, add a Transformer, or implement M3.2.

```sh
python -m novellm prepare-dataset
python -m novellm inspect-dataset
python -m novellm validate-dataset
```

Datasets are written outside Git under `~/Developer/NovelLM-Corpus/datasets/bpe-2048/` as `manifest.json`, `train/`, and `validation/` artifacts. Token counts, split assignments, source hashes, tokenizer hashes, and a canonical manifest integrity digest are recorded without storing novel text in reports. Preparation refuses to replace an existing dataset unless `--overwrite` is supplied, and loading rejects corrupt or incompatible artifacts.

The default context length is 128 tokens with disjoint paragraph windows. Short paragraphs are padded only when a batch is collated; `attention_mask` marks real inputs and `loss_mask` excludes padding from the future loss. No EOS or separator token is invented. Chapter-level splitting is the default; `--split-strategy book` assigns whole books. Batch shuffling is deterministic per seed and epoch, and the final incomplete batch is retained unless `drop_last=True` is requested. `TokenBatch.to_torch()` supports CPU and optional Apple Silicon MPS tensors.

See [docs/dataset-preparation.md](docs/dataset-preparation.md) for the artifact format, provenance rules, windowing and dropped-token accounting, batching API, and validation checks.

## M3.3: Complete decoder-only Transformer assembly

M3.3 adds `NovelLM` in `novellm/model/language_model.py`, a complete decoder-only Transformer assembled from the M3.2 components:

```text
token IDs → token + learned positional embeddings → dropout
          → N Pre-LN Transformer blocks → final LayerNorm
          → vocabulary projection → raw logits
```

The default configuration keeps BPE-2048 (`vocab_size=2048`), `d_model=128`, 4 heads, `d_ff=512`, `max_seq_len=128`, and uses `n_layers=2`. It returns raw `[B, T, 2048]` logits without an internal softmax, propagates the M3.1 `attention_mask` to every block, and supports CPU and Apple MPS.

The input token embedding and output projection share the same parameter object by default (weight tying), so the default model has **677,376 unique parameters** (about 2.71 MB in float32). The untied variant has 939,520. `NovelLM.parameter_summary()` reports the breakdown and confirms shared parameters are counted once. Parameter memory is not total training memory; gradients, optimizer state, activations, and attention temporaries are additional. No training benchmark is performed in this milestone.

`causal_language_model_loss` computes masked next-token cross-entropy. M3.1 batches already provide shifted `target_ids`, so they must not be shifted again; raw token sequences use `logits[:, :-1, :]` against `tokens[:, 1:]`. An empty loss mask raises an error rather than returning NaN.

The model is **randomly initialized and untrained** on the literary corpus. It has no language or story-generation ability yet. The full architecture, weight-tying decision, initialization, mask semantics, causality tests, parameter counts, memory estimates, and CPU/MPS verification are documented in [`docs/language-model.md`](docs/language-model.md).

## M3.4: Transformer training infrastructure and reproducibility

M3.4 adds the reusable training and validation engine for `NovelLM` in `novellm/training/`:
- Attention backward NaN fix for fully masked query rows (`novellm/model/attention.py`).
- Validated training configuration and CPU/MPS seeding (`novellm/training/transformer_config.py`, `novellm/training/reproducibility.py`).
- AdamW optimizer (deduplicating tied weights) and warmup-cosine scheduler (`novellm/training/optimizer.py`, `novellm/training/scheduler.py`).
- Token-weighted training and validation with gradient accumulation, non-finite detection, and JSON Lines metrics (`novellm/training/transformer_engine.py`).
- Atomic checkpointing and deterministic mid-epoch resume (`novellm/training/checkpoint.py`).
- CLI integration under `novellm transformer {train,resume,evaluate,inspect-config,inspect-checkpoint}` (`novellm/__main__.py`).

See [`docs/transformer-training.md`](docs/transformer-training.md) for full details, padding/tied-weight policy, and verification status.

## M3.5: Autoregressive text generation

M3.5 adds autoregressive text generation for trained `NovelLM` Transformer checkpoints in `novellm/generation/`:
- Validated generation configuration (`GenerationConfig`) and isolated seeded sampling (`sample_next_token` with temperature, top-k, greedy decoding, and non-finite logit guards).
- Autoregressive decoding (`generate_text`) with `torch.no_grad()`, `eval()`/mode restoration, sliding `max_seq_len` context-window handling, padding masking, and optional `<|eos|>` stopping.
- CLI integration under `python -m novellm transformer generate`.

Generation capability does not mean the model has learned literary writing; a randomly initialized or untrained model will produce incoherent output. See [`docs/text-generation.md`](docs/text-generation.md) for usage and limitations.
