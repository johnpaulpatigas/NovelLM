# Token dataset preparation and causal batching (M3.1)

M3.1 turns the processed literary corpus and the selected BPE-2048 tokenizer
into a deterministic token dataset for a future decoder-only Transformer. It
does **not** train a model, add embeddings or attention, or implement M3.2.

## What the pipeline guarantees

- **Existing artifacts only.** The pipeline loads the processed books from the
  external corpus workspace and the selected BPE tokenizer through the existing
  `novellm.corpus` and `novellm.tokenizer` APIs. It never retrains the tokenizer,
  rewrites merges, or hardcodes a merge table.
- **Provenance is preserved.** Every stored sequence records its book, chapter,
  paragraph, window index, and tokenizer identity, including a text-free summary
  of source and processed-file SHA-256 hashes.
- **Paragraph boundaries are hard boundaries by default.** With
  `packing_scope=paragraph` (the default), each causal window comes from one
  paragraph only. With `packing_scope=chapter`, consecutive paragraphs inside a
  chapter are concatenated in order with `<|sep|>` between them, then split into
  disjoint windows. Packing never crosses chapter or book boundaries.
- **No leakage.** Evaluation uses whole chapters by default or whole books when
  requested. No chapter appears in both splits, and book-level splits share no
  book.
- **Deterministic output.** Given the same corpus, tokenizer, settings, and
  seed, preparation produces byte-identical token files and the same split
  assignment. Batch shuffling is reproducible per seed and epoch.
- **No invented special tokens in source text.** Ordinary text is encoded with
  the tokenizer's normal byte/BPE path. `<|bos|>`, `<|eos|>`, and `<|sep|>` are
  not interpreted from prose. Chapter packing inserts `<|sep|>` only between
  paragraphs at dataset preparation time. `<|pad|>` is used only for batch
  padding and is always excluded from the loss.
- **Outside Git.** Datasets are written under
  `<corpus-dir>/datasets/<tokenizer-name>/`, which is outside this repository.

## Prerequisites

The external corpus workspace must already contain processed books and the
selected tokenizer:

```text
~/Developer/NovelLM-Corpus/
  processed/*.json
  metadata/books.json
  tokenizers/bpe-2048.json
```

Run `python -m novellm corpus extract` and
`python -m novellm tokenizer-train-bpe --vocab-size 2048` first if needed.
Set `NOVELLM_CORPUS_DIR` to use a different workspace. The tokenizer must have
exactly 2,048 vocabulary entries and the reserved IDs `<|pad|>` = 256,
`<|bos|>` = 257, `<|eos|>` = 258, `<|sep|>` = 259.

## Commands

Prepare the default 128-token chapter-split dataset:

```sh
python -m novellm prepare-dataset
```

Inspect it without printing any novel text:

```sh
python -m novellm inspect-dataset
```

Validate artifact hashes, tokenizer identity, split leakage, and source
provenance:

```sh
python -m novellm validate-dataset
```

Explicit paths and settings:

```sh
python -m novellm prepare-dataset \
  --corpus-dir ~/Developer/NovelLM-Corpus \
  --tokenizer ~/Developer/NovelLM-Corpus/tokenizers/bpe-2048.json \
  --dataset-dir ~/Developer/NovelLM-Corpus/datasets/bpe-2048 \
  --context-length 128 \
  --split-strategy chapter \
  --validation-fraction 0.1 \
  --seed 17
```

`prepare-dataset` refuses to replace a non-empty dataset directory unless
`--overwrite` is supplied. `validate-dataset` reloads the corpus for source
hash checks by default; pass `--skip-corpus` to validate only the artifacts and
tokenizer.

| Option | Default | Meaning |
|---|---|---|
| `--context-length` | `128` | Causal inputs per full sequence. |
| `--split-strategy` | `chapter` | `chapter` or `book`. |
| `--validation-fraction` | `0.1` | Requested validation share. |
| `--seed` | `17` | Split and shuffle seed. |
| `--packing-scope` | `paragraph` | `paragraph` or `chapter` token stream packing. |
| `--overwrite` | off | Replace an existing dataset directory. |

## On-disk format

```text
datasets/bpe-2048/
  manifest.json
  train/
    tokens.bin
    records.jsonl
  validation/
    tokens.bin
    records.jsonl
```

- `tokens.bin` stores contiguous little-endian `uint32` token IDs.
- `records.jsonl` stores one JSON object per sequence. It records the token
  offset and count plus all provenance fields. It never stores paragraph text.
- `manifest.json` records the format name/version, creation time, dataset ID,
  tokenizer identity and SHA-256, corpus source and processed-file hashes,
  sequence settings, split assignments, statistics, and per-file SHA-256
  hashes. The manifest itself carries a canonical SHA-256 integrity digest.

Artifacts are written to temporary files, flushed, and atomically renamed.
The manifest is written last. Loading verifies the manifest integrity digest,
format version, every artifact hash, token counts, sequence ordering,
provenance field types, tokenizer identity, vocabulary bounds, and the absence
of reserved special IDs in stored text. A corrupt or incompatible dataset is
rejected with an actionable error and is never silently replaced.

## Windowing rules

For a paragraph with `n` BPE tokens and `context_length = C`:

1. A full window stores `C + 1` tokens. The first `C` tokens are inputs and the
   next `C` shifted tokens are targets.
2. A paragraph with `2 <= n <= C + 1` is stored as one short window and padded
   only when a batch is collated.
3. A longer paragraph is divided into disjoint windows of `C + 1` tokens.
4. A final remainder with at least two tokens becomes one shorter window using
   the same causal shift.
5. A single-token paragraph, or a final remainder of exactly one token, cannot
   form an input/target pair. Those tokens are excluded and reported as dropped
   tokens in the manifest statistics.

Windows are disjoint by default. Paragraph packing never crosses a paragraph,
chapter, or book boundary. Chapter packing may cross paragraph boundaries within
one chapter using explicit `<|sep|>` delimiters, but never crosses chapters or
books. The pipeline does not insert EOS between paragraphs or invent document
separators beyond `<|sep|>` in chapter mode.

## Batching

`novellm.dataset.iter_batches` and `dataset_batches` yield `TokenBatch` objects
with plain Python tuples, so preparation and inspection are CPU-only and do not
require a GPU. `TokenBatch.to_torch(device)` converts the arrays to `torch.long`
tensors on CPU, CUDA, or Apple Silicon MPS when those devices are available.

```python
from novellm.dataset import dataset_batches, load_prepared_dataset

dataset = load_prepared_dataset("~/Developer/NovelLM-Corpus/datasets/bpe-2048")
for batch in dataset_batches(dataset, "train", batch_size=8, seed=17):
    tensors = batch.to_torch("cpu")
    # Use tensors["input_ids"], tensors["target_ids"], and tensors["loss_mask"].
```

The causal contract is strict:

```text
tokens       = [t0, t1, t2, ..., tn]
input_ids    = [t0, t1, ..., tn-1]
target_ids   = [t1, t2, ..., tn]
```

Short rows are right-padded to the longest row in the same batch, not to the
full context length, so full-window batches contain no padding. `attention_mask`
marks real input positions. `loss_mask` marks real target positions. Padding
positions contain `<|pad|>` and must be ignored by the future loss.

Shuffling is deterministic per `(seed, epoch)`. `shuffle=False` emits stored
order, which is the stable order of book, chapter, paragraph, and window. The
final incomplete batch is retained by default; pass `drop_last=True` to skip
it.

## Statistics and validation

The manifest statistics report book/chapter/paragraph counts, empty and
single-token paragraphs, total/assigned/dropped tokens, train/validation token
and sequence counts, paragraph and sequence length distributions, source and
processed-file hashes, and full split assignments. They contain no novel text.

`validate-dataset` checks:

- manifest format/version and canonical integrity digest,
- tokenizer file hash,
- every split token/record file hash,
- contiguous sequence IDs and token offsets,
- vocabulary bounds and exclusion of reserved special IDs,
- non-empty train and validation splits,
- chapter leakage, and book leakage when using a book split,
- statistics consistency with stored artifacts,
- source and processed-book hashes plus corpus counts when the corpus is loaded.

## Determinism and reproducibility

Preparation sorts books by `book_id` and chapters by index. Chapter assignment
uses a SHA-256-derived local random generator seeded by the configured seed and
the book ID. Book assignment uses the same digest approach. Batch shuffling
uses a digest of the seed and epoch. No ordering depends on Python's
process-randomized `hash`.

The manifest records a `dataset_id` derived from the tokenizer hash, source
hashes, sequence preparation settings, and split assignments. The creation
timestamp is intentionally excluded, so the same inputs produce the same ID.

## Limitations

M3.1 does not implement a Transformer, embeddings, attention, a training loop,
an optimizer, or M3.2. It provides only token artifacts, provenance, splits, and
batches. It does not insert boundary special tokens, pack multiple paragraphs
into one sequence, or perform curriculum sampling.

## Content-Role Filtering

During `load_literary_corpus`, only chapters with `content_role == "narrative"` (or legacy chapters without `content_role`) enter dataset preparation. Chapters classified as `structural`, `supplementary`, or `unknown` are excluded by default, and their counts are recorded in `excluded_role_counts` within the dataset summary metadata.
