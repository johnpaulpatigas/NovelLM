"""Create character-level next-character training pairs."""

from typing import Iterable, Tuple, Union

import torch
from torch import Tensor

from novellm.data.vocabulary import CharacterVocabulary

Documents = Union[str, Iterable[str]]


def make_next_character_pairs(
    documents: Documents,
    vocabulary: CharacterVocabulary,
) -> Tuple[Tensor, Tensor]:
    """Return input and target ID tensors without crossing document edges.

    A string is treated as one document. An iterable of strings supplies
    separate documents. Documents shorter than two characters add no pairs;
    empty input produces two empty ``torch.long`` tensors.
    """
    if isinstance(documents, str):
        document_list = [documents]
    else:
        try:
            document_list = list(documents)
        except TypeError as exc:
            raise TypeError("Documents must be text or an iterable of text documents.") from exc
        if any(not isinstance(document, str) for document in document_list):
            raise TypeError("Every document must be text.")

    input_ids = []
    target_ids = []
    for document in document_list:
        encoded = vocabulary.encode(document)
        input_ids.extend(encoded[:-1])
        target_ids.extend(encoded[1:])
    return (
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(target_ids, dtype=torch.long),
    )
