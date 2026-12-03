"""English literary tokenizer foundations for NovelLM.

M2.1 provides a UTF-8 byte tokenizer with reserved special tokens and a
versioned serialization format.  No learned BPE merges exist yet.
"""

from novellm.tokenizer.base import ByteTokenizer, TokenizerError, TokenId
from novellm.tokenizer.serialization import (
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
    "BASE_BYTE_COUNT",
    "BOS_TOKEN",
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
    "load_tokenizer",
    "save_tokenizer",
    "tokenizer_from_dict",
    "tokenizer_to_dict",
]
