"""Statistical character bigram model based on observed transition counts."""

import math
import random
from typing import Iterable, List, Optional, Sequence, Tuple, Union

from novellm.data.vocabulary import CharacterVocabulary

CorpusInput = Union[str, Iterable[str]]
Matrix = Tuple[Tuple[float, ...], ...]
CountMatrix = Tuple[Tuple[int, ...], ...]


class StatisticalBigramModel:
    """Estimate next-character probabilities from adjacent character counts."""

    def __init__(self, smoothing: float = 0.0) -> None:
        self._validate_smoothing(smoothing)
        self.smoothing = float(smoothing)
        self.vocabulary: Optional[CharacterVocabulary] = None
        self._counts: Optional[CountMatrix] = None
        self._probabilities: Optional[Matrix] = None

    @staticmethod
    def _validate_smoothing(smoothing: float) -> None:
        if not isinstance(smoothing, (int, float)) or isinstance(smoothing, bool):
            raise ValueError("Smoothing must be a finite, non-negative number.")
        try:
            valid = math.isfinite(float(smoothing)) and smoothing >= 0
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError("Smoothing must be a finite, non-negative number.")

    @staticmethod
    def _documents(corpus: CorpusInput) -> List[str]:
        if isinstance(corpus, str):
            documents = [corpus]
        else:
            try:
                documents = list(corpus)
            except TypeError as exc:
                raise TypeError("Corpus must be text or an iterable of text documents.") from exc
            if any(not isinstance(document, str) for document in documents):
                raise TypeError("Every corpus document must be text.")
        if not documents or not any(documents):
            raise ValueError("Cannot fit a bigram model on an empty corpus.")
        return documents

    def fit(
        self,
        corpus: CorpusInput,
        vocabulary: Optional[CharacterVocabulary] = None,
    ) -> "StatisticalBigramModel":
        """Count adjacent characters, keeping each supplied document separate.

        Paragraph separators in a string are ordinary characters and their
        actual adjacent transitions are counted. When an iterable is supplied,
        each string is a separate document and no transition crosses its edge.

        An optional vocabulary can be supplied so evaluation uses exactly the
        same character-to-ID mapping as another model. Only the supplied corpus
        contributes transition counts; the vocabulary itself carries no counts.
        """
        documents = self._documents(corpus)
        if vocabulary is None:
            vocabulary = CharacterVocabulary.from_text("".join(documents))
        elif not isinstance(vocabulary, CharacterVocabulary):
            raise TypeError("Vocabulary must be a CharacterVocabulary instance.")
        size = vocabulary.size
        counts = [[0 for _ in range(size)] for _ in range(size)]
        for document in documents:
            encoded = vocabulary.encode(document)
            for current_id, next_id in zip(encoded, encoded[1:]):
                counts[current_id][next_id] += 1

        immutable_counts: CountMatrix = tuple(tuple(row) for row in counts)
        probabilities: List[Tuple[float, ...]] = []
        alpha = self.smoothing
        for row in immutable_counts:
            row_total = sum(row)
            scale = max(float(row_total), alpha)
            if scale == 0:
                probabilities.append(tuple(0.0 for _ in range(size)))
            else:
                denominator = row_total / scale + (alpha / scale) * size
                probabilities.append(
                    tuple((count / scale + alpha / scale) / denominator for count in row)
                )

        self.vocabulary = vocabulary
        self._counts = immutable_counts
        self._probabilities = tuple(probabilities)
        return self

    @property
    def transition_counts(self) -> CountMatrix:
        """Return the current-character by next-character count matrix."""
        if self._counts is None:
            raise RuntimeError("Fit the bigram model before inspecting transitions.")
        return self._counts

    @property
    def transition_probabilities(self) -> Matrix:
        """Return conditional probabilities in the same row/column order."""
        if self._probabilities is None:
            raise RuntimeError("Fit the bigram model before inspecting transitions.")
        return self._probabilities

    @property
    def total_transitions(self) -> int:
        """Return the number of observed adjacent character pairs."""
        return sum(sum(row) for row in self.transition_counts)

    def counts_for(self, character: str) -> Tuple[int, ...]:
        """Return next-character counts for one current character."""
        row_index = self._character_id(character)
        return self.transition_counts[row_index]

    def probabilities_for(self, character: str) -> Tuple[float, ...]:
        """Return next-character probabilities for one current character."""
        row_index = self._character_id(character)
        return self.transition_probabilities[row_index]

    def _character_id(self, character: str) -> int:
        if self.vocabulary is None:
            raise RuntimeError("Fit the bigram model before generating or inspecting it.")
        if not isinstance(character, str) or len(character) != 1:
            raise ValueError("The current character must be exactly one character.")
        try:
            return self.vocabulary.encode(character)[0]
        except ValueError as exc:
            raise ValueError(
                "Character {!r} is not in the fitted vocabulary.".format(character)
            ) from exc

    @staticmethod
    def _validate_temperature(temperature: float) -> None:
        if not isinstance(temperature, (int, float)) or isinstance(temperature, bool):
            raise ValueError("Temperature must be a finite number greater than zero.")
        try:
            valid = math.isfinite(float(temperature)) and temperature > 0
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError("Temperature must be a finite number greater than zero.")

    @staticmethod
    def _temperature_weights(probabilities: Sequence[float], temperature: float) -> List[float]:
        positive = [probability for probability in probabilities if probability > 0]
        if not positive:
            return []
        log_probabilities = [
            math.log(probability) if probability > 0 else float("-inf")
            for probability in probabilities
        ]
        maximum = max(log_probabilities)
        return [
            math.exp((log_probability - maximum) / temperature)
            if math.isfinite(log_probability)
            else 0.0
            for log_probability in log_probabilities
        ]

    def _sample_next(self, character: str, rng: random.Random, temperature: float) -> Optional[str]:
        character_id = self._character_id(character)
        probabilities = self.transition_probabilities[character_id]
        weights = self._temperature_weights(probabilities, temperature)
        if not weights:
            return None
        assert self.vocabulary is not None
        return rng.choices(self.vocabulary.characters, weights=weights, k=1)[0]

    def next_character(
        self,
        character: str,
        seed: Optional[int] = None,
        temperature: float = 1.0,
    ) -> Optional[str]:
        """Sample one next character, or return None if no transition exists."""
        self._validate_temperature(temperature)
        return self._sample_next(character, random.Random(seed), temperature)

    def generate(
        self,
        start_character: str,
        length: int,
        seed: Optional[int] = None,
        temperature: float = 1.0,
    ) -> str:
        """Generate up to ``length`` characters, including the starting one.

        With zero smoothing, generation ends early if the current character has
        no observed outgoing transitions. The returned text then has fewer
        characters than requested rather than inventing an invalid transition.
        """
        self._validate_temperature(temperature)
        if not isinstance(length, int) or isinstance(length, bool) or length < 0:
            raise ValueError("Generation length must be a non-negative integer.")
        self._character_id(start_character)
        if length == 0:
            return ""

        rng = random.Random(seed)
        output = [start_character]
        while len(output) < length:
            next_character = self._sample_next(output[-1], rng, temperature)
            if next_character is None:
                break
            output.append(next_character)
        return "".join(output)
