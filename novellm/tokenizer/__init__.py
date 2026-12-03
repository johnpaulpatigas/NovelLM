"""English literary tokenizer foundations for NovelLM.

M2.1 provides a UTF-8 byte tokenizer with reserved special tokens and a
versioned serialization format.  No learned BPE merges exist yet.
"""

from novellm.tokenizer.base import ByteTokenizer, TokenizerError, TokenId
from novellm.tokenizer.bpe import BPEMerge, BPETokenizer
from novellm.tokenizer.bpe_trainer import (
    ALGORITHM_VERSION,
    BPETrainingConfig,
    load_corpus_paragraphs,
    train_bpe,
    train_bpe_from_corpus,
)
from novellm.tokenizer.evaluation import (
    compare_tokenizers,
    evaluate_tokenizer_on_paragraphs,
)
from novellm.tokenizer.serialization import (
    BPE_FORMAT_VERSION,
    FORMAT_NAME,
    FORMAT_VERSION,
    TokenizerFormatError,
    load_tokenizer,
    save_tokenizer,
    tokenizer_from_dict,
    tokenizer_to_dict,
)
from novellm.tokenizer.special_tokens import (
    BOS_TOKEN,
    DEFAULT_SPECIAL_TOKENS,
    EOS_TOKEN,
    PAD_TOKEN,
    SEP_TOKEN,
    SpecialToken,
    SpecialTokenSet,
)
from novellm.tokenizer.vocabulary import BASE_BYTE_COUNT, ByteVocabulary, Token

__all__ = [
    "ALGORITHM_VERSION",
    "BASE_BYTE_COUNT",
    "BOS_TOKEN",
    "BPE_FORMAT_VERSION",
    "BPEMerge",
    "BPETokenizer",
    "BPETrainingConfig",
    "ByteTokenizer",
    "ByteVocabulary",
    "DEFAULT_SPECIAL_TOKENS",
    "EOS_TOKEN",
    "FORMAT_NAME",
    "FORMAT_VERSION",
    "PAD_TOKEN",
    "SEP_TOKEN",
    "SpecialToken",
    "SpecialTokenSet",
    "Token",
    "TokenId",
    "TokenizerError",
    "TokenizerFormatError",
    "compare_tokenizers",
    "evaluate_tokenizer_on_paragraphs",
    "load_corpus_paragraphs",
    "load_tokenizer",
    "save_tokenizer",
    "tokenizer_from_dict",
    "tokenizer_to_dict",
    "train_bpe",
    "train_bpe_from_corpus",
]
