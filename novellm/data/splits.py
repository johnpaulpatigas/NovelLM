"""Deterministic document-first train and validation preparation."""

import random
from dataclasses import dataclass
from typing import Iterable, Tuple, Union

import torch
from torch import Tensor

from novellm.data.pairs import make_next_character_pairs
from novellm.data.vocabulary import CharacterVocabulary

CorpusDocuments = Union[str, Iterable[str]]


@dataclass(frozen=True)
class CharacterDataSplit:
    """Character pairs and source documents kept separate by split."""

    vocabulary: CharacterVocabulary
    train_inputs: Tensor
    train_targets: Tensor
    validation_inputs: Tensor
    validation_targets: Tensor
    train_documents: Tuple[str, ...]
    validation_documents: Tuple[str, ...]


def split_documents(
    documents: CorpusDocuments,
    validation_fraction: float = 0.1,
    seed: int = 17,
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Split source text before creating pairs, without sharing boundaries.

    One continuous string is divided at one character boundary. The pair that
    would cross that boundary is intentionally omitted. Multiple strings are
    shuffled deterministically and assigned whole to one side.
    """
    if (
        not isinstance(validation_fraction, (int, float))
        or isinstance(validation_fraction, bool)
        or not 0.0 < validation_fraction < 1.0
    ):
        raise ValueError("Validation fraction must be a number strictly between 0 and 1.")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("Split seed must be an integer.")

    if isinstance(documents, str):
        source_documents = [documents]
    else:
        try:
            source_documents = list(documents)
        except TypeError as exc:
            raise TypeError("Corpus must be text or an iterable of text documents.") from exc
        if any(not isinstance(document, str) for document in source_documents):
            raise TypeError("Every corpus document must be text.")

    if not source_documents or not any(source_documents):
        raise ValueError("Cannot split an empty corpus.")
    nonempty_documents = [document for document in source_documents if document]

    if len(nonempty_documents) == 1:
        document = nonempty_documents[0]
        if len(document) < 4:
            raise ValueError(
                "A single document needs at least four characters for non-empty train and validation pairs."
            )
        boundary = int(len(document) * (1.0 - validation_fraction))
        boundary = max(2, min(boundary, len(document) - 2))
        train_documents = (document[:boundary],)
        validation_documents = (document[boundary:],)
    else:
        shuffled = list(nonempty_documents)
        random.Random(seed).shuffle(shuffled)
        validation_count = max(1, round(len(shuffled) * validation_fraction))
        validation_count = min(validation_count, len(shuffled) - 1)
        validation_documents = tuple(shuffled[:validation_count])
        train_documents = tuple(shuffled[validation_count:])

    if not train_documents or not validation_documents:
        raise ValueError("The split must contain both training and validation documents.")
    return tuple(train_documents), tuple(validation_documents)


def prepare_character_data(
    documents: CorpusDocuments,
    validation_fraction: float = 0.1,
    seed: int = 17,
) -> CharacterDataSplit:
    """Split source documents and then encode separate next-character pairs."""
    train_documents, validation_documents = split_documents(
        documents, validation_fraction=validation_fraction, seed=seed
    )
    all_text = "".join(train_documents + validation_documents)
    vocabulary = CharacterVocabulary.from_text(all_text)
    train_inputs, train_targets = make_next_character_pairs(train_documents, vocabulary)
    validation_inputs, validation_targets = make_next_character_pairs(
        validation_documents, vocabulary
    )
    if train_inputs.numel() == 0:
        raise ValueError("Training split contains no next-character pairs.")
    if validation_inputs.numel() == 0:
        raise ValueError("Validation split contains no next-character pairs.")
    return CharacterDataSplit(
        vocabulary=vocabulary,
        train_inputs=train_inputs,
        train_targets=train_targets,
        validation_inputs=validation_inputs,
        validation_targets=validation_targets,
        train_documents=train_documents,
        validation_documents=validation_documents,
    )
