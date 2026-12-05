# NovelLM corpus preparation: M2.2

M2.2 adds local EPUB ingestion for the external NovelLM research corpus. The
goal is to preserve literary structure and paragraph text faithfully, not to
clean prose, split sentences, train a tokenizer, or train a model. The raw
EPUBs stay outside this repository and are never modified.

## 1. Corpus workspace

By default the corpus lives at `~/Developer/NovelLM-Corpus/`:

```text
NovelLM-Corpus/
  raw/                 original .epub files (read-only input)
  processed/           one JSON file per book
  metadata/books.json  manifest of books and processed files
  reports/             validation and statistics reports
```

Set `NOVELLM_CORPUS_DIR` or pass `--corpus-dir` to use another workspace.

Nothing in this workspace is committed. `.gitignore` excludes `*.epub` and
`NovelLM-Corpus/` in addition to repository-local corpus artifacts.

## 2. Commands

```sh
python -m novellm corpus inspect
python -m novellm corpus extract
python -m novellm corpus validate
python -m novellm corpus stats
python -m novellm corpus list
```

All commands accept `--corpus-dir PATH`.

- `inspect` reads metadata, EPUB version, spine size, and TOC size without
  writing extracted text.
- `extract` reads every `raw/*.epub`, writes `processed/<book_id>.json`, and
  refreshes `metadata/books.json`. Use `--rights-declaration` to record the
  rights basis for the local corpus.
- `validate` checks schema, content, source SHA-256 values, and manifest
  consistency, then writes `reports/validation.json`.
- `stats` recomputes deterministic corpus statistics from processed paragraph
  text and writes `reports/corpus-stats.json`.
- `list` prints the manifest entries.

Exit codes are `0` for success (warnings do not fail a command), `1` for
processing or validation errors, and `2` for invalid arguments or a missing
corpus directory.

## 3. Processing model

`EbookLib` reads the EPUB container, package metadata, spine, and table of
contents. `BeautifulSoup` with `lxml` reads each XHTML document. The extractor:

- follows spine order and maps table-of-contents links to spine documents;
- treats each TOC entry as the start of a chapter and ends it at the next TOC
  entry, the next structural document, or the end of the spine;
- combines EPUB 2 heading-only chapter files with the following content file;
- preserves chapter titles, source-document names, headings, paragraph order,
  and explicit `<br>` line breaks;
- excludes cover, title page, copyright, navigation, dedication,
  acknowledgments, about-the-author, other-titles, back-cover, and similar
  structural pages;
- keeps prologues, epilogues, epigraphs, and titled literary front matter when
  the TOC presents them as content;
- records empty structural scene-break elements with their paragraph position.

If no usable TOC exists, all readable spine documents are combined into one
chapter and an extraction warning is recorded. `inspect` and `extract` report
missing TOC targets, duplicate TOC targets, skipped documents, and parse
failures.

Paragraph text is preserved as authored. Whitespace inside a paragraph is
collapsed for consistent storage, `<br>` becomes `\n`, and non-breaking spaces
and Unicode typography are retained. The extractor never lowercases, rewrites
dialogue, corrects spelling, changes punctuation, or sentence-splits prose.

## 4. Processed-book schema

Each processed file contains:

- `schema_version` (currently `1`);
- a stable `book_id` derived from the source SHA-256;
- `metadata` from the EPUB (`title`, `authors`, `language`, identifier,
  publisher, date, description, rights, subjects);
- `source` with original filename, SHA-256, size, and format;
- `provenance` with the user-supplied rights declaration and local
  `processing_scope`;
- ordered `chapters` with IDs, titles, headings, source documents, spine span,
  scene breaks, and paragraphs;
- each paragraph's stable ID, normalized `text`, original `raw_text`, and kind;
- an `extraction_report` with status and explicit issues;
- a `validation` report;
- reproducible `statistics`;
- `processed_at_utc` and a versioned `configuration` record describing the
  cleaning policy and word-tokenization method.

The file format is UTF-8 JSON with sorted keys. Writes go to a temporary file
in the destination directory, are flushed and synced, and replace the target
atomically only after the complete document is written. A source EPUB is hashed
before and after extraction; if it changes during processing, the result is
rejected.

## 5. Safe replacement policy

A processed file is reused only when its recorded source SHA-256 matches the
current raw EPUB. `extract` skips that book. If an existing processed file is
unreadable, or its recorded source differs, extraction fails without
overwriting it.

`--force` deliberately re-extracts and replaces processed files. Use it only
after reviewing why the source or prior output changed. Raw EPUBs are always
opened read-only.

## 6. Validation

Validation reports errors and warnings without deleting or rewriting content.
It checks:

- required schema fields and supported schema version;
- book, chapter, and paragraph ID uniqueness;
- non-empty chapters and paragraphs;
- chapter source documents and reading order;
- source SHA-256 consistency and manifest agreement;
- control characters, replacement characters, repeated whitespace, possible
  HTML/CSS residue, suspiciously long paragraphs, and navigation residue;
- very short chapters and duplicate long paragraphs as warnings.

Validation is conservative: warnings identify text that may need review, but
only structural or integrity failures are errors.

## 7. Statistics and word counting

Statistics are deterministic for the same processed text. They include chapter,
paragraph, word, character, non-whitespace character, and vocabulary counts;
per-book summaries; most frequent words and punctuation; quotation-mark
frequency; and Unicode character distribution.

A word is a Unicode letter sequence that may contain internal apostrophes or
hyphens. Digits and standalone punctuation are not words. Frequencies use
case-folded word forms. These statistics are descriptive and do not implement
the M2.1 tokenizer or claim literary quality.

## 8. Scope and limitations

M2.2 is English-only and local-only. It does not use pretrained models, external
APIs, cloud processing, BPE learning, a Transformer, or multilingual analysis.
It does not alter the M2.1 byte tokenizer or the M1 bigram models.

EPUBs vary widely. The extractor uses the table of contents rather than
heuristics alone, records skipped documents, and treats ambiguous structure as
a warning instead of silently inventing chapters. Unusual EPUBs may still need
manual review of the extraction report.

The two source books are processed only into the external local corpus. No raw
or processed novel text, manifest, or report is committed. Published metadata
may not match a user's rights declaration; that discrepancy is recorded in
`provenance` and should be resolved by the corpus owner before any use beyond
local research.

## Content-Role Classification and Reprocessing

Each extracted section in `chapters` carries a `content_role` field:

- `narrative`: Story prose (chapters, prologues, epilogues) used for narrative training.
- `structural`: Part dividers and organizational headings (e.g., `PART I`) with no prose paragraphs.
- `supplementary`: Publishing back matter such as author Q&A tables, discussion questions, reading guides, and previews/advertisements. Preserved in the processed JSON with `source_documents` provenance, and excluded from narrative training by default.
- `unknown`: Ambiguous or unclassified sections. Preserved in the processed JSON, listed in `extraction_report.unknown_sections`, flagged with an `unknown_content_role` warning during validation, and excluded from narrative training.

Classification combines TOC/navigation metadata, document headings and titles, HTML structure (tables, lists, links), content characteristics, and spine position.

To inspect classification counts, check `extraction_report.classification_counts` in a processed book JSON or run `novellm corpus validate --corpus-dir <path>`. To safely reprocess an existing corpus without modifying raw EPUBs, run:

```bash
python -m novellm corpus extract --corpus-dir ~/Developer/NovelLM-Corpus --force
python -m novellm corpus validate --corpus-dir ~/Developer/NovelLM-Corpus
```
