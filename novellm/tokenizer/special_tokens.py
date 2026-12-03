"""Reserved special tokens for NovelLM tokenizers.

Byte-level encoding does not require an unknown token: every valid UTF-8
string is representable from the 256 base byte tokens.  The special tokens
below are reserved for the future decoder-only Transformer and are never
produced by ordinary text encoding.
"""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Tuple

BASE_VOCABULARY_SIZE = 256

PAD_TOKEN = "<|pad|>"
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
SEP_TOKEN = "<|sep|>"


@dataclass(frozen=True)
class SpecialToken:
    """A reserved token and the fixed ID assigned to it."""

    token: str
    id: int
    purpose: str


# IDs are assigned immediately after the 256 byte IDs and must remain stable
# across serialization and future tokenizer versions.
DEFAULT_SPECIAL_TOKENS: Tuple[SpecialToken, ...] = (
    SpecialToken(
        PAD_TOKEN,
        256,
        "Batch padding for fixed-length training sequences; never inferred from text.",
    ),
    SpecialToken(
        BOS_TOKEN,
        257,
        "Beginning-of-sequence marker for document or chapter starts.",
    ),
    SpecialToken(
        EOS_TOKEN,
        258,
        "End-of-sequence marker for document or chapter termination.",
    ),
    SpecialToken(
        SEP_TOKEN,
        259,
        "Optional separator between packed documents or text segments.",
    ),
)


class SpecialTokenSet:
    """Ordered, validated collection of reserved special tokens."""

    def __init__(self, tokens: Iterable[SpecialToken]) -> None:
        values = tuple(tokens)
        seen_tokens: Dict[str, int] = {}
        seen_ids: Dict[int, str] = {}
        for special in values:
            if not isinstance(special, SpecialToken):
                raise TypeError("Special-token entries must be SpecialToken instances.")
            if not isinstance(special.token, str) or not special.token:
                raise ValueError("Special tokens must be non-empty strings.")
            if not isinstance(special.id, int) or isinstance(special.id, bool):
                raise TypeError("Special-token IDs must be integers.")
            if special.id < BASE_VOCABULARY_SIZE:
                raise ValueError(
                    "Special-token ID {} collides with the byte vocabulary (0-{}).".format(
                        special.id, BASE_VOCABULARY_SIZE - 1
                    )
                )
            if special.token in seen_tokens:
                raise ValueError(
                    "Duplicate special-token string {!r}.".format(special.token)
                )
            if special.id in seen_ids:
                raise ValueError(
                    "Duplicate special-token ID {} for {!r} and {!r}.".format(
                        special.id, seen_ids[special.id], special.token
                    )
                )
            seen_tokens[special.token] = special.id
            seen_ids[special.id] = special.token

        ordered = tuple(sorted(values, key=lambda special: special.id))
        expected_ids = tuple(range(BASE_VOCABULARY_SIZE, BASE_VOCABULARY_SIZE + len(ordered)))
        actual_ids = tuple(special.id for special in ordered)
        if actual_ids != expected_ids:
            raise ValueError(
                "Special-token IDs must be contiguous from {}; got {}.".format(
                    BASE_VOCABULARY_SIZE, list(actual_ids)
                )
            )
        self._tokens: Tuple[SpecialToken, ...] = ordered
        self._by_token: Mapping[str, SpecialToken] = {
            special.token: special for special in ordered
        }
        self._by_id: Mapping[int, SpecialToken] = {
            special.id: special for special in ordered
        }

    @classmethod
    def default(cls) -> "SpecialTokenSet":
        """Return the reserved token set used by NovelLM."""
        return cls(DEFAULT_SPECIAL_TOKENS)

    @property
    def tokens(self) -> Tuple[SpecialToken, ...]:
        """Return special tokens ordered by ID."""
        return self._tokens

    @property
    def size(self) -> int:
        """Return the number of reserved special tokens."""
        return len(self._tokens)

    def id_for_token(self, token: str) -> int:
        """Return the reserved ID for a special-token string."""
        try:
            return self._by_token[token].id
        except KeyError as exc:
            raise ValueError("Unknown special token {!r}.".format(token)) from exc

    def token_for_id(self, token_id: int) -> str:
        """Return the special-token string for a reserved ID."""
        try:
            return self._by_id[token_id].token
        except KeyError as exc:
            raise ValueError(
                "ID {} is not a reserved special-token ID.".format(token_id)
            ) from exc

    def is_special_id(self, token_id: int) -> bool:
        """Return whether an ID is reserved for a special token."""
        return token_id in self._by_id

    def to_dicts(self) -> List[Dict[str, object]]:
        """Return a deterministic, JSON-compatible representation."""
        return [
            {"token": special.token, "id": special.id, "purpose": special.purpose}
            for special in self._tokens
        ]
