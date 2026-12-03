"""The fixed base vocabulary of all 256 UTF-8 byte values."""

from types import MappingProxyType
from typing import Mapping, Tuple, Union

BASE_BYTE_COUNT = 256

Token = Union[bytes, str]


class ByteVocabulary:
    """Map byte values 0-255 to stable IDs and reversible byte tokens.

    The ID of a base token is exactly its byte value.  Tokens are exposed as
    one-byte ``bytes`` objects so that no text normalization or character
    reinterpretation is required.  Learned BPE tokens in a later milestone
    will use longer ``bytes`` objects with IDs after the special tokens.
    """

    def __init__(self) -> None:
        self._tokens: Tuple[bytes, ...] = tuple(
            bytes([value]) for value in range(BASE_BYTE_COUNT)
        )
        self._token_to_id: Mapping[bytes, int] = MappingProxyType(
            {token: value for value, token in enumerate(self._tokens)}
        )
        self._id_to_token: Mapping[int, bytes] = MappingProxyType(
            {value: token for value, token in enumerate(self._tokens)}
        )

    @property
    def size(self) -> int:
        """Return the number of base byte tokens."""
        return len(self._tokens)

    @property
    def tokens(self) -> Tuple[bytes, ...]:
        """Return byte tokens in ID order."""
        return self._tokens

    @property
    def token_to_id(self) -> Mapping[bytes, int]:
        """Return the read-only byte-token-to-ID mapping."""
        return self._token_to_id

    @property
    def id_to_token(self) -> Mapping[int, bytes]:
        """Return the read-only ID-to-byte-token mapping."""
        return self._id_to_token

    def id_for_byte(self, value: int) -> int:
        """Return the vocabulary ID for a byte value."""
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("Byte values must be integers.")
        if value < 0 or value >= BASE_BYTE_COUNT:
            raise ValueError(
                "Byte value {} is outside the range 0-{}.".format(
                    value, BASE_BYTE_COUNT - 1
                )
            )
        return value

    def byte_for_id(self, token_id: int) -> int:
        """Return the byte value for a base token ID."""
        if not isinstance(token_id, int) or isinstance(token_id, bool):
            raise TypeError("Token IDs must be integers.")
        if token_id < 0 or token_id >= BASE_BYTE_COUNT:
            raise ValueError(
                "ID {} is not a base byte ID (0-{}).".format(
                    token_id, BASE_BYTE_COUNT - 1
                )
            )
        return token_id
