"""Deterministic book-level and chapter-level dataset splitting."""

from __future__ import annotations

import hashlib
import random
from typing import Any, Iterable, List, Sequence, Tuple

ChapterKey = Tuple[str, int]


def _validate_fraction(validation_fraction: float) -> float:
    if (
        not isinstance(validation_fraction, (int, float))
        or isinstance(validation_fraction, bool)
        or not 0.0 < float(validation_fraction) < 1.0
    ):
        raise ValueError(
            "Validation fraction must be a number strictly between 0 and 1."
        )
    return float(validation_fraction)


def _validate_seed(seed: int) -> int:
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("Split seed must be an integer.")
    return seed


def _validation_count(item_count: int, validation_fraction: float) -> int:
    count = int(round(item_count * validation_fraction))
    return max(1, min(item_count - 1, count))


def _rng(seed: int, namespace: str, key: str) -> random.Random:
    digest = hashlib.sha256(
        "{}:{}:{}".format(seed, namespace, key).encode("utf-8")
    ).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def split_book_ids(
    book_ids: Iterable[str],
    validation_fraction: float = 0.1,
    seed: int = 17,
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Assign whole books to train or validation without sharing a book.

    Returns ``(train_book_ids, validation_book_ids)``, both sorted.  At least
    one book must remain on each side.  A two-book corpus therefore always
    yields one training book and one validation book, regardless of the
    requested fraction.
    """
    fraction = _validate_fraction(validation_fraction)
    seed = _validate_seed(seed)
    values = list(book_ids)
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError("Every book ID must be a non-empty string.")
    if len(set(values)) != len(values):
        raise ValueError("Book IDs must be unique.")
    ordered = sorted(values)
    if len(ordered) < 2:
        raise ValueError(
            "Book-level splitting requires at least 2 books; found {}.".format(
                len(ordered)
            )
        )
    validation_count = _validation_count(len(ordered), fraction)
    shuffled = list(ordered)
    _rng(seed, "book-level", "").shuffle(shuffled)
    validation = tuple(sorted(shuffled[:validation_count]))
    train = tuple(sorted(shuffled[validation_count:]))
    if set(train).intersection(validation):
        raise AssertionError("Book-level split assigned a book twice.")
    return train, validation


def _parse_chapter_keys(
    chapter_keys: Iterable[ChapterKey],
) -> List[ChapterKey]:
    keys: List[ChapterKey] = []
    for key in chapter_keys:
        if not isinstance(key, (tuple, list)) or len(key) != 2:
            raise ValueError(
                "Chapter keys must be (book_id, chapter_index) pairs; got {!r}.".format(
                    key
                )
            )
        book_id, chapter_index = key
        if not isinstance(book_id, str) or not book_id:
            raise ValueError("Chapter book IDs must be non-empty strings.")
        if (
            not isinstance(chapter_index, int)
            or isinstance(chapter_index, bool)
            or chapter_index < 0
        ):
            raise ValueError("Chapter indexes must be non-negative integers.")
        keys.append((book_id, chapter_index))
    if len(set(keys)) != len(keys):
        raise ValueError("Chapter keys must be unique.")
    return keys


def split_chapter_keys(
    chapter_keys: Iterable[ChapterKey],
    validation_fraction: float = 0.1,
    seed: int = 17,
) -> Tuple[Tuple[ChapterKey, ...], Tuple[ChapterKey, ...]]:
    """Assign whole chapters to train or validation without sharing a chapter.

    Books with at least two chapters contribute chapters to both partitions.
    Single-chapter books are assigned as whole units, but the final assignment
    still guarantees a non-empty training and validation side.  The result
    depends only on the set of keys, the seed, and the fraction, not on input
    order.
    """
    fraction = _validate_fraction(validation_fraction)
    seed = _validate_seed(seed)
    keys = _parse_chapter_keys(chapter_keys)
    if len(keys) < 2:
        raise ValueError(
            "Chapter-level splitting requires at least 2 chapters; found {}.".format(
                len(keys)
            )
        )

    by_book: dict = {}
    for key in keys:
        by_book.setdefault(key[0], []).append(key)

    training: List[ChapterKey] = []
    validation: List[ChapterKey] = []
    singletons: List[ChapterKey] = []

    for book_id in sorted(by_book):
        book_keys = sorted(by_book[book_id], key=lambda item: item[1])
        if len(book_keys) < 2:
            singletons.extend(book_keys)
            continue
        shuffled = list(book_keys)
        _rng(seed, "chapter-level", book_id).shuffle(shuffled)
        validation_count = _validation_count(len(shuffled), fraction)
        validation.extend(shuffled[:validation_count])
        training.extend(shuffled[validation_count:])

    if singletons:
        shuffled_singletons = sorted(singletons)
        _rng(seed, "chapter-level-singletons", "").shuffle(shuffled_singletons)
        for key in shuffled_singletons:
            total = len(training) + len(validation) + 1
            target_validation = max(
                1, min(total - 1, int(round(total * fraction)))
            )
            if not validation:
                validation.append(key)
            elif not training:
                training.append(key)
            elif len(validation) < target_validation:
                validation.append(key)
            else:
                training.append(key)

    if not training or not validation:
        raise ValueError(
            "Chapter-level split produced an empty partition; the corpus has "
            "insufficient chapters."
        )
    if set(training).intersection(validation):
        raise AssertionError("Chapter-level split assigned a chapter twice.")
    return tuple(sorted(training)), tuple(sorted(validation))


def chapter_keys_for_books(books: Sequence[Any]) -> Tuple[ChapterKey, ...]:
    """Return stable chapter keys from loaded corpus books."""
    return tuple(
        (book.book_id, chapter.chapter_index)
        for book in books
        for chapter in book.chapters
    )
