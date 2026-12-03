"""Byte-level tokenizer encoding and decoding.

This milestone implements a faithful UTF-8 byte tokenizer.  It assigns each
UTF-8 byte to its own token ID but performs no subword merging yet.
"""

from types import MappingProxyType
from typing import Iterable, List, Mapping, Optional

from novellm.tokenizer.special_tokens import SpecialTokenSet
from novellm.tokenizer.vocabulary import BASE_BYTE_COUNT, ByteVocabulary, Token

TokenId = int


class TokenizerError(ValueError):
    """Base error for tokenizer encoding, decoding, and format problems."""


class ByteTokenizer:
    """UTF-8 byte tokenizer with explicitly reserved special tokens.

    ID assignment is fixed:

    * ``0``-``255``: the corresponding UTF-8 byte value.
    * ``256`` onward: reserved special tokens in ascending ID order.
    * Later BPE milestones: learned merge tokens after the special tokens.

    ``encode`` never interprets text as a special token.  Literal strings such
    as ``"<|bos|>"`` are encoded as ordinary UTF-8 bytes.  Use
    ``encode_special`` when a reserved token is intentionally required.
    """

    tokenizer_type = "byte"

    def __init__(
        self,
        vocabulary: Optional[ByteVocabulary] = None,
        special_tokens: Optional[SpecialTokenSet] = None,
    ) -> None:
        self._vocabulary = vocabulary if vocabulary is not None else ByteVocabulary()
        self._special_tokens = (
            special_tokens if special_tokens is not None else SpecialTokenSet.default()
        )

        token_to_id = dict(self._vocabulary.token_to_id)
        id_to_token: dict = dict(self._vocabulary.id_to_token)
        for special in self._special_tokens.tokens:
            if special.id in id_to_token:
                raise TokenizerError(
                    "Special-token ID {} collides with an existing token ID.".format(
                        special.id
                    )
                )
            token_to_id[special.token] = special.id
            id_to_token[special.id] = special.token

        self._token_to_id: Mapping[Token, int] = MappingProxyType(token_to_id)
        self._id_to_token: Mapping[int, Token] = MappingProxyType(id_to_token)
        self._vocab_size = len(self._id_to_token)

    @property
    def vocab_size(self) -> int:
        """Return the total vocabulary size, including special tokens."""
        return self._vocab_size

    @property
    def base_vocabulary_size(self) -> int:
        """Return the number of base UTF-8 byte tokens."""
        return self._vocabulary.size

    @property
    def special_tokens(self) -> SpecialTokenSet:
        """Return the reserved special-token set."""
        return self._special_tokens

    @property
    def token_to_id(self) -> Mapping[Token, int]:
        """Return the read-only token-to-ID mapping."""
        return self._token_to_id

    @property
    def id_to_token(self) -> Mapping[int, Token]:
        """Return the read-only ID-to-token mapping."""
        return self._id_to_token

    def encode(self, text: str) -> List[TokenId]:
        """Encode text as UTF-8 byte IDs without special-token interpretation."""
        if not isinstance(text, str):
            raise TypeError("Text must be a string; got {!r}.".format(type(text).__name__))
        try:
            encoded = text.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise TokenizerError(
                "Text contains a Unicode code point that cannot be encoded as UTF-8: "
                "{!r}.".format(exc.object[exc.start : exc.end])
            ) from exc
        return list(encoded)

    def encode_batch(self, texts: Iterable[str]) -> List[List[TokenId]]:
        """Encode several strings independently."""
        return [self.encode(text) for text in texts]

    def special_token_id(self, token: str) -> TokenId:
        """Return the reserved ID for a special-token string."""
        return self._special_tokens.id_for_token(token)

    def encode_special(self, token: str) -> List[TokenId]:
        """Encode exactly one explicit special token as a one-ID sequence."""
        return [self.special_token_id(token)]

    def decode_special(self, token_id: TokenId) -> str:
        """Return the special-token string for a reserved ID."""
        if not isinstance(token_id, int) or isinstance(token_id, bool):
            raise TypeError("Token IDs must be integers; got {!r}.".format(token_id))
        return self._special_tokens.token_for_id(token_id)

    def decode(
        self, token_ids: Iterable[TokenId], include_special: bool = False
    ) -> str:
        """Decode byte IDs back to text.

        Byte IDs are decoded strictly as UTF-8; malformed byte sequences raise
        ``TokenizerError`` instead of being silently replaced.  Special-token
        IDs are rejected unless ``include_special`` is true, which keeps
        ordinary text decoding separate from explicit reserved-token decoding.
        """
        if isinstance(token_ids, (str, bytes)):
            raise TypeError("Token IDs must be an iterable of integers.")
        parts: List[str] = []
        byte_buffer = bytearray()
        for token_id in token_ids:
            if not isinstance(token_id, int) or isinstance(token_id, bool):
                raise TypeError("Token IDs must be integers; got {!r}.".format(token_id))
            if token_id < 0 or token_id >= self._vocab_size:
                raise TokenizerError(
                    "Token ID {} is outside the vocabulary range 0-{}.".format(
                        token_id, self._vocab_size - 1
                    )
                )
            if token_id < BASE_BYTE_COUNT:
                byte_buffer.append(token_id)
                continue
            if not include_special:
                raise TokenizerError(
                    "Token ID {} is the special token {!r}; pass include_special=True "
                    "to decode reserved tokens explicitly.".format(
                        token_id, self.decode_special(token_id)
                    )
                )
            if byte_buffer:
                parts.append(self._decode_utf8(bytes(byte_buffer)))
                byte_buffer.clear()
            parts.append(self.decode_special(token_id))
        if byte_buffer:
            parts.append(self._decode_utf8(bytes(byte_buffer)))
        return "".join(parts)

    def decode_batch(
        self, token_sequences: Iterable[Iterable[TokenId]], include_special: bool = False
    ) -> List[str]:
        """Decode several token sequences independently."""
        return [
            self.decode(sequence, include_special=include_special)
            for sequence in token_sequences
        ]

    @staticmethod
    def _decode_utf8(data: bytes) -> str:
        try:
            return data.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise TokenizerError(
                "Token IDs produce invalid UTF-8 at byte offset {}: {}. "
                "Decoding never substitutes replacement characters.".format(
                    exc.start, exc.reason
                )
            ) from exc

    def __repr__(self) -> str:
        return "ByteTokenizer(vocab_size={}, special_tokens={})".format(
            self.vocab_size, self._special_tokens.size
        )
