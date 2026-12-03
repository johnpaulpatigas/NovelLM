# NovelLM M2.4: Held-Out Literary Tokenizer Evaluation

## 1. Why Book-Level Held-Out Evaluation Matters

In-sample BPE evaluation measures how well a tokenizer compresses the exact text used to learn its merge table. That does not establish whether learned merges generalize to unseen novels.

To test generalization without data leakage, NovelLM M2.4 enforces strict book-level isolation:
- **No random paragraph splitting** across books.
- **No cross-book merge learning**: each tokenizer is trained exclusively on one novel.
- **No held-out leakage**: the evaluation novel is never used to select or modify merges.
- **Paragraph-boundary preservation**: merges never cross paragraph, chapter, or book boundaries.

## 2. Two-Way Experiment Design

| Experiment | Training Book | Held-Out Evaluation Book |
|---|---|---|
| **Experiment A** | `book-b0af72503778351f` (31 chapters, 2,722 paragraphs) | `book-e4fe3b365c929ea5` (28 chapters, 3,267 paragraphs) |
| **Experiment B** | `book-e4fe3b365c929ea5` (28 chapters, 3,267 paragraphs) | `book-b0af72503778351f` (31 chapters, 2,722 paragraphs) |

Both directions are evaluated at target vocabulary sizes **512, 1,024, 2,048, and 4,096**, compared against the **260-token UTF-8 byte baseline** (`min_frequency=2`, `algorithm_version=novellm-bpe-v1`).

## 3. Evaluation Metrics and Formulas

- **Compression ratio vs. byte baseline**: `total_utf8_bytes / total_tokens`
- **Token count reduction (%)**: `100 * (1 - total_tokens / total_utf8_bytes)`
- **Learned vocabulary utilization (%)**: `100 * learned_tokens_used / learned_vocab_size`
  - Base byte tokens (`0..255`) and reserved special tokens (`256..259`) are tracked separately from learned merge tokens (`260..`).
  - Unused special tokens are never counted against learned-vocabulary utilization.
- **Relative compression degradation (%)**: `100 * (train_compression - held_out_compression) / train_compression`
- **Exactness**: Every paragraph in every evaluation book is encoded and decoded; any `decode(encode(p)) != p` is a release-blocking failure.

## 4. Training vs. Held-Out Results

### Experiment A (Train: `book-b0af72503778351f` → Eval: `book-e4fe3b365c929ea5`)

| Vocab Size | Learned Merges | In-Sample Compression | Held-Out Compression | Relative Degradation | Held-Out Learned Util. | Held-Out Multi-Byte Bytes | Round-Trip Failures |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 252 | 2.2622x | 2.1105x | 6.71% | 97.62% | 82.51% | 0 |
| 1,024 | 764 | 3.0004x | 2.7245x | 9.20% | 97.77% | 91.58% | 0 |
| 2,048 | 1,788 | 3.7493x | 3.2495x | 13.33% | 96.14% | 94.72% | 0 |
| 4,096 | 3,836 | 4.5948x | 3.7551x | 18.28% | 91.16% | 96.62% | 0 |

### Experiment B (Train: `book-e4fe3b365c929ea5` → Eval: `book-b0af72503778351f`)

| Vocab Size | Learned Merges | In-Sample Compression | Held-Out Compression | Relative Degradation | Held-Out Learned Util. | Held-Out Multi-Byte Bytes | Round-Trip Failures |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 252 | 2.1908x | 2.1332x | 2.63% | 96.83% | 83.70% | 0 |
| 1,024 | 764 | 2.8702x | 2.7428x | 4.44% | 95.03% | 92.32% | 0 |
| 2,048 | 1,788 | 3.5744x | 3.2963x | 7.78% | 93.34% | 95.50% | 0 |
| 4,096 | 3,836 | 4.3645x | 3.8468x | 11.86% | 89.70% | 97.17% | 0 |

## 5. Serialization and Integrity Verification

Every trained tokenizer was saved to JSON, reloaded via `load_tokenizer`, and verified for:
- Exact preservation of `vocab_size`, special-token IDs, merge ranks, merge token IDs, `training_config`, and `corpus_provenance`.
- Identical `encode` and `decode` outputs before and after reload.
- SHA-256 integrity validation rejecting tampered JSON files.
- Backward compatibility with M2.1 byte-only tokenizer files.

## 6. Long-Input Benchmark Methodology

`novellm/tokenizer/benchmark.py` measures encoding/decoding time, throughput (MB/s), peak traced memory, and round-trip exactness on deterministic synthetic English literary text across 6 workloads:
- `short_paragraph` (~64 B)
- `typical_paragraph` (~400 B)
- `long_paragraph` (~2 KB)
- `chapter_sized` (~20 KB)
- `multi_chapter` (~200 KB)
- `multi_megabyte` (~2 MB)

## 7. Default Tokenizer Selection

**Recommended default for M3 model development: `BPE-2048` (2,048 vocabulary).**

Justification:
- **Held-out compression**: Achieves **3.25x–3.30x** compression on unseen text (vs. 2.72x–2.74x for 1,024 and 3.76x–3.85x for 4,096), representing **94.7%–95.5%** of held-out bytes in multi-byte tokens.
- **Vocabulary utilization**: Retains **93.3%–96.1%** learned-token utilization on held-out text, whereas `BPE-4096` drops to **89.7%–91.2%** and suffers **11.9%–18.3%** relative compression degradation.
- **Hardware fit (MacBook Air M1, 8 GB unified memory)**: A 2,048-entry embedding table and output projection is compact, keeps sequence lengths ~3.3x shorter than byte-level, and avoids the diminishing returns and larger softmax/embedding footprint of 4,096 on a small corpus.

## 8. Limitations

- **Two-book corpus**: Both novels are by the same author, which may overstate cross-book generalization compared to a multi-author corpus.
- **Compression ≠ literary understanding**: Byte-level BPE learns frequent subword/word byte sequences; it does not learn narrative structure, character consistency, or plot.
