"""Byte-level Byte Pair Encoding (BPE) tokenizer for English literary text."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from novellm.tokenizer.base import TokenId, TokenizerError
from novellm.tokenizer.special_tokens import SpecialTokenSet
from novellm.tokenizer.vocabulary import BASE_BYTE_COUNT, ByteVocabulary, Token


@dataclass(frozen=True)
class BPEMerge:
    """A single learned BPE merge operation.

    Attributes:
        rank: Contiguous 0-based merge order.
        left_id: Token ID of the left symbol.
        right_id: Token ID of the right symbol.
        result_id: Deterministic token ID assigned to the merged symbol.
        merged_bytes: Exact UTF-8 byte sequence represented by ``result_id``.
        frequency: Pair frequency observed when this merge was selected.
    """

    rank: int
    left_id: int
    right_id: int
    result_id: int
    merged_bytes: bytes
    frequency: int = 0


class BPETokenizer:
    """UTF-8 byte-level BPE tokenizer with reserved special tokens.

    ID assignment is deterministic:
    * ``0``-``255``: base UTF-8 byte values.
    * ``256``-``259`` (or ``256 + len(special_tokens) - 1``): reserved special tokens.
    * ``260`` onward: learned BPE merge tokens in ascending merge-rank order.
    """

    tokenizer_type = "bpe"

    def __init__(
        self,
        merges: Iterable[BPEMerge] = (),
        vocabulary: Optional[ByteVocabulary] = None,
        special_tokens: Optional[SpecialTokenSet] = None,
        target_vocab_size: Optional[int] = None,
        training_config: Optional[Mapping[str, Any]] = None,
        corpus_provenance: Optional[Mapping[str, Any]] = None,
        training_stats: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self._vocabulary = vocabulary if vocabulary is not None else ByteVocabulary()
        self._special_tokens = (
            special_tokens if special_tokens is not None else SpecialTokenSet.default()
        )
        self._merges: Tuple[BPEMerge, ...] = tuple(merges)
        self._target_vocab_size = target_vocab_size
        self._training_config = dict(training_config) if training_config is not None else None
        self._corpus_provenance = (
            dict(corpus_provenance) if corpus_provenance is not None else None
        )
        self._training_stats = dict(training_stats) if training_stats is not None else None

        token_to_id: Dict[Token, int] = dict(self._vocabulary.token_to_id)
        id_to_token: Dict[int, Token] = dict(self._vocabulary.id_to_token)
        for special in self._special_tokens.tokens:
            if special.id in id_to_token:
                raise TokenizerError(
                    "Special-token ID {} collides with an existing token ID.".format(
                        special.id
                    )
                )
            token_to_id[special.token] = special.id
            id_to_token[special.id] = special.token

        first_merge_id = BASE_BYTE_COUNT + self._special_tokens.size
        special_ids = {special.id for special in self._special_tokens.tokens}
        seen_pairs: set = set()
        merge_ranks: Dict[Tuple[int, int], Tuple[int, int]] = {}

        for expected_rank, merge in enumerate(self._merges):
            if merge.rank != expected_rank:
                raise TokenizerError(
                    "Merge ranks must be contiguous from 0; expected {}, got {}.".format(
                        expected_rank, merge.rank
                    )
                )
            expected_id = first_merge_id + expected_rank
            if merge.result_id != expected_id:
                raise TokenizerError(
                    "Merge result_id must be {}; got {}.".format(
                        expected_id, merge.result_id
                    )
                )
            if merge.left_id not in id_to_token or merge.right_id not in id_to_token:
                raise TokenizerError(
                    "Merge {} references unavailable token IDs ({}, {}).".format(
                        merge.rank, merge.left_id, merge.right_id
                    )
                )
            if merge.left_id in special_ids or merge.right_id in special_ids:
                raise TokenizerError(
                    "Special tokens cannot participate in BPE merges (rank {}).".format(
                        merge.rank
                    )
                )
            pair = (merge.left_id, merge.right_id)
            if pair in seen_pairs:
                raise TokenizerError("Duplicate BPE merge pair {}.".format(pair))
            seen_pairs.add(pair)

            left_bytes = id_to_token[merge.left_id]
            right_bytes = id_to_token[merge.right_id]
            if not isinstance(left_bytes, bytes) or not isinstance(right_bytes, bytes):
                raise TokenizerError("BPE merges can only combine byte-derived tokens.")
            expected_bytes = left_bytes + right_bytes
            if merge.merged_bytes != expected_bytes:
                raise TokenizerError(
                    "Merge {} bytes mismatch: expected {!r}, got {!r}.".format(
                        merge.rank, expected_bytes, merge.merged_bytes
                    )
                )

            token_to_id[merge.merged_bytes] = merge.result_id
            id_to_token[merge.result_id] = merge.merged_bytes
            merge_ranks[pair] = (merge.rank, merge.result_id)

        self._merge_ranks = merge_ranks
        self._token_to_id: Mapping[Token, int] = MappingProxyType(token_to_id)
        self._id_to_token: Mapping[int, Token] = MappingProxyType(id_to_token)
        self._vocab_size = len(self._id_to_token)

    @property
    def vocab_size(self) -> int:
        """Return the total vocabulary size, including special tokens and merges."""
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
    def merges(self) -> Tuple[BPEMerge, ...]:
        """Return learned BPE merges in rank order."""
        return self._merges

    @property
    def target_vocab_size(self) -> Optional[int]:
        """Return the configured target vocabulary size, if any."""
        return self._target_vocab_size

    @property
    def training_config(self) -> Optional[Dict[str, Any]]:
        """Return a copy of the training configuration metadata, if present."""
        return dict(self._training_config) if self._training_config is not None else None

    @property
    def corpus_provenance(self) -> Optional[Dict[str, Any]]:
        """Return a copy of the corpus provenance metadata, if present."""
        return dict(self._corpus_provenance) if self._corpus_provenance is not None else None

    @property
    def training_stats(self) -> Optional[Dict[str, Any]]:
        """Return a copy of the training statistics metadata, if present."""
        return dict(self._training_stats) if self._training_stats is not None else None

    @property
    def token_to_id(self) -> Mapping[Token, int]:
        """Return the read-only token-to-ID mapping."""
        return self._token_to_id

    @property
    def id_to_token(self) -> Mapping[int, Token]:
        """Return the read-only ID-to-token mapping."""
        return self._id_to_token

    def encode(self, text: str) -> List[TokenId]:
        """Encode text as UTF-8 bytes and apply learned BPE merges in rank order."""
        if not isinstance(text, str):
            raise TypeError("Text must be a string; got {!r}.".format(type(text).__name__))
        try:
            encoded = text.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise TokenizerError(
                "Text contains a Unicode code point that cannot be encoded as UTF-8: "
                "{!r}.".format(exc.object[exc.start : exc.end])
            ) from exc

        tokens: List[int] = list(encoded)
        if len(tokens) < 2 or not self._merge_ranks:
            return tokens

        merge_ranks = self._merge_ranks
        while len(tokens) >= 2:
            best_rank: Optional[int] = None
            best_pair: Optional[Tuple[int, int]] = None
            best_result: Optional[int] = None
            for idx in range(len(tokens) - 1):
                pair = (tokens[idx], tokens[idx + 1])
                entry = merge_ranks.get(pair)
                if entry is not None:
                    rank, result_id = entry
                    if best_rank is None or rank < best_rank:
                        best_rank = rank
                        best_pair = pair
                        best_result = result_id
            if best_pair is None or best_result is None:
                break

            new_tokens: List[int] = []
            i = 0
            n = len(tokens)
            left_target, right_target = best_pair
            while i < n:
                if i + 1 < n and tokens[i] == left_target and tokens[i + 1] == right_target:
                    new_tokens.append(best_result)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens

        return tokens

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
        """Decode token IDs back into a UTF-8 string."""
        parts: List[str] = []
        byte_buffer = bytearray()

        def flush_bytes() -> None:
            if not byte_buffer:
                return
            try:
                parts.append(bytes(byte_buffer).decode("utf-8", errors="strict"))
            except UnicodeDecodeError as exc:
                raise TokenizerError(
                    "Token IDs do not form valid UTF-8: {}.".format(exc)
                ) from exc
            byte_buffer.clear()

        for token_id in token_ids:
            if not isinstance(token_id, int) or isinstance(token_id, bool):
                raise TypeError("Token IDs must be integers; got {!r}.".format(token_id))
            if token_id not in self._id_to_token:
                raise TokenizerError("Unknown token ID {}.".format(token_id))
            token = self._id_to_token[token_id]
            if isinstance(token, bytes):
                byte_buffer.extend(token)
            else:
                if include_special:
                    flush_bytes()
                    parts.append(token)
        flush_bytes()
        return "".join(parts)
