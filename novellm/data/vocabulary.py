"""Deterministic character vocabulary and text encoding helpers."""

from typing import Iterable, List, Tuple


class CharacterVocabulary:
    """Map each distinct character to a stable integer ID and back."""

    def __init__(self, characters: Iterable[str]) -> None:
        ordered_characters = tuple(characters)
        if not ordered_characters:
            raise ValueError("A character vocabulary cannot be empty.")
        if any(not isinstance(character, str) or len(character) != 1 for character in ordered_characters):
            raise ValueError("Each vocabulary entry must be exactly one character.")
        if len(set(ordered_characters)) != len(ordered_characters):
            raise ValueError("Vocabulary characters must be unique.")

        self._characters: Tuple[str, ...] = ordered_characters
        self._char_to_id = {character: index for index, character in enumerate(ordered_characters)}

    @classmethod
    def from_text(cls, text: str) -> "CharacterVocabulary":
        """Build a vocabulary with characters ordered by Unicode code point."""
        if not text:
            raise ValueError("Cannot build a character vocabulary from empty text.")
        return cls(sorted(set(text)))

    @property
    def characters(self) -> Tuple[str, ...]:
        """Return the vocabulary entries in ID order."""
        return self._characters

    @property
    def size(self) -> int:
        """Return the number of distinct characters."""
        return len(self._characters)

    def encode(self, text: str) -> List[int]:
        """Convert text to IDs, raising a clear error for an unknown character."""
        unknown = sorted(set(text).difference(self._char_to_id))
        if unknown:
            raise ValueError("Text contains characters outside the vocabulary: {}".format(repr(unknown)))
        return [self._char_to_id[character] for character in text]

    def decode(self, ids: Iterable[int]) -> str:
        """Convert integer IDs back to text."""
        decoded: List[str] = []
        for index in ids:
            if not isinstance(index, int) or isinstance(index, bool):
                raise TypeError("Character IDs must be integers; got {!r}.".format(index))
            if index < 0 or index >= self.size:
                raise ValueError("Character ID {} is outside the vocabulary range.".format(index))
            decoded.append(self._characters[index])
        return "".join(decoded)
