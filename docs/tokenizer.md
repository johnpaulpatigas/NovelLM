# NovelLM English literary tokenizer: M2.1 foundations

This document describes the tokenizer architecture established in M2.1. M2.1 is
a foundation milestone: it implements a complete UTF-8 byte tokenizer,
reserved special tokens, deterministic vocabulary mappings, versioned
serialization, and exact round-trip decoding. **It does not implement learned
Byte Pair Encoding (BPE) merges.** Subword compression begins in M2.2.

## 1. Why move from characters to tokens?

The M1 models operate on individual characters. A character vocabulary is
simple and lossless, but every letter consumes one position in the model's
context window. A 1,000-character passage also has roughly 1,000 character
positions, regardless of how predictable the words are.

Token-level modeling groups frequently occurring byte sequences into single
tokens. A future learned BPE vocabulary can represent common words, word
fragments, punctuation patterns, and dialogue conventions with fewer positions
than a character vocabulary. That leaves more of the decoder-only Transformer's
finite context window available for narrative structure: earlier scenes,
character voices, chapter-level continuity, and long-range plot context.

M2.1 deliberately stops before merge learning. It establishes the byte
foundation, stable IDs, special-token policy, serialization, and tests that a
BPE implementation can build on without changing the public tokenizer API.

## 2. Why byte-level BPE?

Byte-level BPE has several properties that fit an English novel project:

- **Complete coverage without an unknown token.** Every valid UTF-8 string is
  a sequence of bytes, so any English text can be encoded. The tokenizer does
  not need `<|unk|>` for ordinary text.
- **Exact preservation.** Encoding and decoding are reversible. The tokenizer
  does not normalize case, punctuation, whitespace, spelling, or Unicode
  typography.
- **Literary typography support.** Curly quotation marks, typographic
  apostrophes, em dashes, en dashes, ellipses, non-breaking spaces, and other
  Unicode characters are represented by their exact UTF-8 bytes.
- **Room for learned compression.** M2.2 can learn merges over byte sequences
  without changing the base vocabulary contract or invalidating byte IDs.
- **No pretrained dependency.** The vocabulary is built from the project's own
  data rather than a downloaded tokenizer.

The project remains English-only. Byte-level encoding does not introduce
language detection or multilingual processing.

## 3. Why design around English literary text?

Novel text is not a stream of short conversational sentences. It contains long
paragraphs, dialogue and attribution, internal thoughts, chapter headings,
scene breaks, italics represented as text, contractions, possessives, unusual
proper nouns, invented terminology, numbers, dates, and abbreviations. A
tokenizer that only handles casual sentences would damage or fragment these
structures.

M2.1 therefore tests exact preservation of original synthetic literary
passages covering:

- descriptive prose and long paragraphs;
- short paragraphs and paragraph boundaries;
- dialogue, dialogue attribution, and quotation marks;
- internal thoughts and italic-style `*text*` markers;
- chapter headings and scene breaks;
- contractions and possessives;
- curly apostrophes and curly quotation marks;
- em dashes, en dashes, and ellipses;
- uncommon fictional names and invented vocabulary;
- numbers, dates, abbreviations, tabs, spaces, and newlines.

No published novel passage is used as a fixture. The fixtures are original
synthetic text written for this project.

## 4. Why include all 256 byte values?

UTF-8 is a variable-width encoding. ASCII English letters and punctuation use
one byte, while characters such as curly quotes, em dashes, and accented
letters use several bytes. If the base vocabulary omitted even one byte value,
some valid UTF-8 strings could not be represented.

The base vocabulary therefore contains exactly 256 byte tokens. Byte value `b`
always receives token ID `b`. This gives a fixed, simple, and reversible base
layer with no unknown-token fallback for ordinary text.

Note that not every individual byte is valid UTF-8 on its own. Bytes such as
`0xFF` or a lone continuation byte are valid vocabulary tokens, but decoding a
sequence that does not form valid UTF-8 raises a clear error. The decoder never
substitutes replacement characters or silently discards data.

## 5. Special tokens

M2.1 reserves four special tokens. Each has a defined future use for a
decoder-only Transformer:

| Token | ID | Purpose |
|---|---:|---|
| `<|pad|>` | 256 | Batch padding for fixed-length training sequences. |
| `<|bos|>` | 257 | Beginning-of-sequence marker for documents or chapters. |
| `<|eos|>` | 258 | End-of-sequence marker for document or chapter termination. |
| `<|sep|>` | 259 | Optional separator between packed documents or segments. |

`<|unk|>` is intentionally **not** included. Byte-level encoding does not need
an unknown token for ordinary text, and this project avoids adding tokens
without a concrete use.

Special-token rules:

- Special IDs begin at 256 and never collide with byte IDs.
- `encode(text)` never interprets ordinary text as a special token. The literal
  string `"<|bos|>"` is encoded as ordinary UTF-8 bytes.
- `encode_special("<|bos|>")` and `special_token_id(...)` are the explicit
  special-token encoding path.
- `decode(ids)` rejects special IDs by default. `decode(ids,
  include_special=True)` renders them explicitly, so ordinary byte decoding and
  reserved-token decoding remain distinguishable.
- Special IDs are contiguous and stable after serialization.

## 6. Token ID assignment

The ID policy is deterministic and versioned:

1. IDs `0`-`255` are the UTF-8 byte values. Byte value `b` maps to ID `b`.
2. IDs `256`-`259` are the reserved special tokens, ordered by their fixed IDs.
3. Future learned BPE merge tokens receive IDs `260`, `261`, and so on, in the
   deterministic merge-learning order defined in M2.2.

In M2.1 the vocabulary size is **260**: 256 base tokens plus 4 special tokens.
There are no learned tokens. `token_to_id` maps one-byte `bytes` objects for
base tokens and `str` special-token strings; `id_to_token` is its exact inverse.
Duplicate tokens and duplicate IDs are rejected when the vocabulary is built or
loaded.

## 7. Encoding and decoding behavior

### Encoding

`encode(text)`:

1. Requires a Python `str`.
2. Encodes it to UTF-8 with strict error handling.
3. Returns one integer token ID per UTF-8 byte.

No normalization is applied. Nothing is lowercased, uppercased, collapsed, or
rewritten. If a string contains an unencodable lone surrogate, encoding raises
a `TokenizerError` instead of replacing it.

### Decoding

`decode(token_ids)`:

1. Validates that every entry is an integer and within vocabulary range.
2. Reconstructs the byte sequence.
3. Decodes it strictly as UTF-8.

Malformed UTF-8 raises `TokenizerError`. Replacement characters are never
silently inserted. Empty input decodes to an empty string. Batch methods encode
and decode each string independently while preserving input order.

Example:

```python
from novellm.tokenizer import ByteTokenizer

tokenizer = ByteTokenizer()
ids = tokenizer.encode("She couldn't believe it.")
assert tokenizer.decode(ids) == "She couldn't believe it."
assert tokenizer.encode_special("<|bos|>") == [257]
assert tokenizer.decode([257], include_special=True) == "<|bos|>"
```

## 8. English literary punctuation and Unicode typography

Punctuation is never treated as a separate rule-based category. Each character
is simply UTF-8 bytes. This preserves:

- straight and curly quotation marks (`"`, `'`, `“`, `”`, `‘`, `’`);
- apostrophes in contractions and possessives (`couldn't`, `Elowen's`);
- hyphens, em dashes, and en dashes (`-`, `—`, `–`);
- ellipses as three periods or the single `…` character;
- semicolons, colons, commas, parentheses, and brackets;
- paragraph breaks (`\n\n`), line breaks, tabs, ordinary spaces, and
  non-breaking spaces;
- chapter headings and scene-break markers as ordinary text;
- italic-style markers such as `*text*`.

The tokenizer preserves the exact original string, including its choice of
punctuation style. Converting a curly quote to a straight quote is not the
tokenizer's job; any such transformation would have to be an explicit,
documented preprocessing decision in a later milestone.

## 9. Serialization

The tokenizer is saved as deterministic, versioned JSON. Pickle is not used.
The format contains:

- `format`: `"novellm-tokenizer"`;
- `format_version`: `1`;
- `tokenizer_type`: `"byte"`;
- fixed English/no-normalization/UTF-8 metadata;
- the complete base byte vocabulary (`0`-`255`);
- special-token definitions with IDs and purposes;
- `merges`: `[]` in M2.1;
- `vocab_size`;
- a SHA-256 integrity digest over the canonical payload.

`save_tokenizer` writes atomically through a temporary file and
`os.replace`. `load_tokenizer` rejects malformed JSON, non-UTF-8 files,
duplicate JSON keys, unsupported versions, unsupported tokenizer types,
incompatible metadata, duplicate or non-contiguous special IDs, duplicate
special-token strings, invalid byte lists, non-empty merges in a byte
tokenizer, vocabulary-size mismatches, and integrity failures. Corrupt files
are never silently repaired.

Example payload shape:

```json
{
  "format": "novellm-tokenizer",
  "format_version": 1,
  "tokenizer_type": "byte",
  "metadata": {
    "base_encoding": "UTF-8",
    "language_scope": "English",
    "normalization": "none",
    "token_order": "byte values 0-255, then special tokens by ID, then learned merges in merge order"
  },
  "base_vocabulary": {
    "kind": "utf8-byte",
    "size": 256,
    "byte_values": [0, 1, "...", 255]
  },
  "special_tokens": [
    {"token": "<|pad|>", "id": 256, "purpose": "..."},
    {"token": "<|bos|>", "id": 257, "purpose": "..."}
  ],
  "merges": [],
  "vocab_size": 260,
  "integrity": {"algorithm": "sha256", "digest": "..."}
}
```

The `merges` field is present specifically so M2.2 can add learned merge
records without changing the file's outer shape. M2.1 loaders reject non-empty
merges because no merge-learning algorithm exists yet.

## 10. Command-line inspection

The existing CLI now includes:

```sh
python -m novellm tokenizer-info
python -m novellm tokenizer-encode "She couldn't believe it."
python -m novellm tokenizer-decode 83 104 101
python -m novellm tokenizer-decode 257 --include-special
```

`tokenizer-info` prints the tokenizer type, total vocabulary size, base byte
vocabulary size, special-token IDs, and the fact that zero learned BPE merges
exist. The encode command prints the exact token IDs and the decoded text. The
decode command prints the decoded text, and requires `--include-special` to
render reserved IDs.

## 11. What M2.1 implements

- UTF-8 byte encoding and strict decoding.
- All 256 byte values in a stable base vocabulary.
- Four reserved special tokens with explicit encoding/decoding paths.
- Reversible token-to-ID and ID-to-token mappings.
- Versioned JSON save/load with integrity validation.
- Original synthetic English literary fixtures and round-trip tests.
- Tokenizer inspection CLI commands.
- Documentation of the ID policy and future BPE extension points.

## 12. What M2.2 will implement

M2.2 will implement deterministic Byte Pair Encoding merge **learning** over a
defined English corpus. It will:

- learn merge pairs and assign new token IDs after the special tokens;
- serialize the learned merge list in the existing `merges` field;
- extend the public tokenizer interface without breaking M2.1 callers;
- add BPE vocabularies while retaining the 256-byte base and reserved special
  IDs;
- evaluate how tokenization changes sequence length on literary text.

M2.2 will not change the rule that ordinary text is never silently normalized
or interpreted as a special token.

## 13. Effects on model training

Tokenization changes the economics of later milestones:

- **Vocabulary size.** M2.1 has 260 tokens. Learned BPE will increase this to a
  configured size (for example, a few thousand tokens), trading embedding and
  output-projection parameters for shorter sequences.
- **Sequence length.** Byte tokens are finer-grained than subword tokens. Long
  novels will produce many more byte positions than learned-token positions.
  M2.2 must measure the actual reduction on literary text rather than assuming
  a fixed ratio.
- **Context-window efficiency.** Shorter token sequences allow a fixed-length
  Transformer context to cover more words, dialogue turns, and narrative
  detail.
- **Training throughput.** Shorter sequences can reduce per-example compute,
  but larger vocabularies make the output projection and softmax more
  expensive. The net effect must be measured.
- **Novel-length processing.** A full novel cannot fit in one context window.
  Efficient tokens plus later chunking or retrieval work will be necessary;
  tokenization alone does not solve long-range memory.

## 14. Limitations

- M2.1 performs **no subword compression** and **no BPE merge learning**. It is
  a byte tokenizer.
- Byte-level sequences are longer than character-level or word-level sequences
  for the same text and are not yet efficient for Transformer training.
- The tokenizer does not parse dialogue, identify speakers, or understand
  literary structure. It preserves the bytes that carry that structure.
- The fixtures are small synthetic test passages, not a literary benchmark.
- The tokenizer cannot fix inconsistent source formatting and intentionally
  does not try.


## M2.3: Byte-Level BPE Merge Learning

NovelLM extends the M2.1 UTF-8 byte tokenizer with deterministic frequency-based Byte Pair Encoding (BPE) merge learning (`novellm.tokenizer.bpe`, `novellm.tokenizer.bpe_trainer`, `novellm.tokenizer.evaluation`).

### Why BPE?

BPE is a compression and vocabulary-learning component, not a language model. By merging frequent adjacent byte/token pairs into larger subword tokens, BPE reduces token sequence lengths and increases bytes per token, allowing future sequence models to fit more literary context into a fixed context window.

### Algorithm & Tie-Breaking

- **Base representation**: UTF-8 bytes (`0`–`255`) with reserved special tokens (`256`–`259`).
- **Paragraph-independent training**: Each paragraph from the M2.2 processed corpus is encoded independently. Merges never cross paragraph, chapter, or book boundaries.
- **Narrative-only corpus loading**: `load_corpus_paragraphs()` includes only chapters with `content_role == "narrative"` (excluding `structural`, `supplementary`, and `unknown` chapters) so BPE vocabulary matches the narrative text used for dataset preparation. Legacy chapters without a `content_role` field are treated as `narrative` for backward compatibility.
- **Pair selection**: At each step, the most frequent eligible pair with count `>= min_frequency` is selected. Ties are broken deterministically by lexicographic `(left_id, right_id)` order.
- **ID assignment**: The first learned merge receives ID `260` (immediately after the 4 special tokens), and each subsequent merge receives `260 + rank`.
- **Encoding & decoding**: `BPETokenizer.encode(text)` converts text to UTF-8 bytes and applies learned merges in trained rank order. `BPETokenizer.decode(token_ids)` reconstructs the exact original UTF-8 bytes.

### Serialization (Format Version 2)

- `FORMAT_VERSION = 1` (`tokenizer_type = "byte"`) remains backward-compatible for byte-only tokenizers.
- `FORMAT_VERSION = 2` (`tokenizer_type = "bpe"`) stores ordered `merges`, `target_vocab_size`, `training_config`, `corpus_provenance`, `training_stats`, and SHA-256 `integrity`.

### CLI Commands

```bash
python -m novellm tokenizer-train-bpe --vocab-size 512
python -m novellm tokenizer-train-bpe --vocab-size 1024
python -m novellm tokenizer-train-bpe --vocab-size 2048
python -m novellm tokenizer-train-bpe --vocab-size 4096
python -m novellm tokenizer-evaluate-bpe
```

Trained tokenizers and reports are saved outside the Git repository under `~/Developer/NovelLM-Corpus/tokenizers/` and `~/Developer/NovelLM-Corpus/reports/`.

### Known Limitations

- `BPETokenizer.encode` applies merges by scanning for the lowest-rank pair per merge step, which is exact but not yet cached for multi-megabyte single-string inputs.
- BPE does not learn grammar, plot structure, or narrative consistency; it only learns subword frequency compression.

## M2.4 Held-Out Evaluation & Default Selection

Book-level two-way held-out evaluation (`python -m novellm tokenizer-evaluate-heldout`) and long-input benchmarking (`python -m novellm tokenizer-benchmark`) are documented in [docs/tokenizer-evaluation.md](docs/tokenizer-evaluation.md). Based on held-out compression (3.25x–3.30x), learned-vocabulary utilization (93.3%–96.1%), and memory fit on MacBook Air M1 (8 GB), **BPE-2048** is selected as the default tokenizer for M3.
