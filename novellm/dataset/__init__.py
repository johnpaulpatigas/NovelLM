"""Deterministic token-dataset preparation and causal batching for M3.1.

This package loads the existing processed literary corpus and BPE-2048
tokenizer, preserves book/chapter/paragraph provenance, creates leakage-free
chapter or book splits, stores reloadable token artifacts outside Git, and
yields causal language-model batches.  No model training happens here.
"""

from novellm.dataset.batching import (
    DEFAULT_SEED,
    TokenBatch,
    batch_count,
    batch_summary,
    dataset_batches,
    deterministic_order,
    iter_batches,
)
from novellm.dataset.dataset import (
    DATASET_FORMAT_NAME,
    DATASET_FORMAT_VERSION,
    MANIFEST_FILENAME,
    RECORDS_FILENAME,
    SPLIT_NAMES,
    TOKENS_FILENAME,
    CorpusBook,
    CorpusChapter,
    CorpusParagraph,
    DatasetConfig,
    DatasetError,
    DatasetSplit,
    LiteraryCorpus,
    PreparedDataset,
    TokenSequence,
    TokenizerReference,
    default_dataset_dir,
    load_prepared_dataset,
    save_prepared_dataset,
)
from novellm.dataset.inspection import (
    compute_dataset_statistics,
    format_dataset_summary,
    length_summary,
    validate_prepared_dataset,
)
from novellm.dataset.preparation import (
    EXPECTED_BPE_2048_VOCAB_SIZE,
    ParagraphWindowPlan,
    encode_corpus,
    load_literary_corpus,
    load_verified_tokenizer,
    pack_chapter_paragraph_tokens,
    prepare_and_save_dataset,
    prepare_dataset,
    window_paragraph_tokens,
)
from novellm.dataset.splitting import (
    chapter_keys_for_books,
    split_book_ids,
    split_chapter_keys,
)

__all__ = [
    "DATASET_FORMAT_NAME",
    "DATASET_FORMAT_VERSION",
    "DEFAULT_SEED",
    "EXPECTED_BPE_2048_VOCAB_SIZE",
    "MANIFEST_FILENAME",
    "RECORDS_FILENAME",
    "SPLIT_NAMES",
    "TOKENS_FILENAME",
    "CorpusBook",
    "CorpusChapter",
    "CorpusParagraph",
    "DatasetConfig",
    "DatasetError",
    "DatasetSplit",
    "LiteraryCorpus",
    "ParagraphWindowPlan",
    "PreparedDataset",
    "TokenBatch",
    "TokenSequence",
    "TokenizerReference",
    "batch_count",
    "batch_summary",
    "chapter_keys_for_books",
    "compute_dataset_statistics",
    "dataset_batches",
    "default_dataset_dir",
    "deterministic_order",
    "encode_corpus",
    "format_dataset_summary",
    "iter_batches",
    "length_summary",
    "load_literary_corpus",
    "load_prepared_dataset",
    "load_verified_tokenizer",
    "pack_chapter_paragraph_tokens",
    "prepare_and_save_dataset",
    "prepare_dataset",
    "save_prepared_dataset",
    "split_book_ids",
    "split_chapter_keys",
    "validate_prepared_dataset",
    "window_paragraph_tokens",
]
