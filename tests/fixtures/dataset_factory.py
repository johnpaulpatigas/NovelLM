"""Builders for original synthetic processed corpora and test tokenizers.

No published book text is used.  The corpus mirrors the M2.2 processed-book
schema closely enough to exercise M3.1 loading and provenance while keeping
chapter-level and book-level splits small and fast.
"""

from __future__ import annotations

import hashlib
import json
import random
import string
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from novellm.tokenizer import save_tokenizer, train_bpe


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


_SHORT_PARAGRAPHS = (
    "The bell rang once.",
    "No one answered.",
    "Rain gathered in the empty lane.",
    "She waited by the low wall.",
    "The lamp burned without a sound.",
    "A gull crossed the grey water.",
    "The letter remained unopened.",
    "Morning arrived behind the hill.",
)

_MEDIUM_PARAGRAPHS = (
    "Elowen set the satchel beside the door and listened to the rain, "
    "counting the slow drops that found their way through the broken gutter.",
    "The archive had no clock, so the afternoon was measured in the turning "
    "of pages and the distant complaint of the harbor bell.",
    "Mister Vaskerly frowned at the threshold, as though the open door had "
    "asked him a question he did not wish to answer.",
    "Beyond the last fence the path divided, and she chose the higher road "
    "because it passed above the drowned chapel and the old bell.",
    "The innkeeper's cat claimed the warmest chair while the travelers' boots "
    "left dark prints across the floorboards and the stove ticked softly.",
    "A thin rain began at dusk, blurring the lanterns along the quay until "
    "the whole harbor looked like a page left too long in the weather.",
)

_LONG_PARAGRAPH = (
    "Beyond the last fence the path divided, one branch climbing toward the "
    "ruined observatory and the other slipping down through bracken to the "
    "shore; Elowen had walked both before, though never at this hour, and she "
    "remembered how the wind changed on the ridge, how it carried the mineral "
    "smell of the sea over the sweet rot of leaves, and how the gulls wheeled "
    "above the drowned chapel as if they alone understood what the tide had "
    "taken. She buttoned her coat, checked the clasp of the satchel, and chose "
    "the higher road, because the lower one passed the place where the "
    "fisherman had found the bell, and she was not yet ready to hear its story "
    "again."
)


def _book_specs() -> List[Dict[str, Any]]:
    return [
        {
            "book_id": "book-lantern-archive",
            "title": "The Lantern Archive",
            "author": "Synthetic Author",
            "chapters": [
                {
                    "chapter_id": "lantern-01",
                    "title": "The Quiet Door",
                    "paragraphs": [
                        (_SHORT_PARAGRAPHS[0], "paragraph"),
                        (_LONG_PARAGRAPH, "paragraph"),
                        (_MEDIUM_PARAGRAPHS[0], "paragraph"),
                    ],
                },
                {
                    "chapter_id": "lantern-02",
                    "title": "Rain on the Archive",
                    "paragraphs": [
                        (_SHORT_PARAGRAPHS[2], "paragraph"),
                        (_MEDIUM_PARAGRAPHS[1], "paragraph"),
                        (_LONG_PARAGRAPH, "paragraph"),
                        ("* * *", "scene_break"),
                    ],
                },
                {
                    "chapter_id": "lantern-03",
                    "title": "The Salt Road",
                    "paragraphs": [
                        (_MEDIUM_PARAGRAPHS[3], "paragraph"),
                        (_SHORT_PARAGRAPHS[4], "paragraph"),
                        (_LONG_PARAGRAPH, "paragraph"),
                    ],
                },
            ],
        },
        {
            "book_id": "book-low-field",
            "title": "Bells in the Low Field",
            "author": "Synthetic Author",
            "chapters": [
                {
                    "chapter_id": "bells-01",
                    "title": "A Bell at Dusk",
                    "paragraphs": [
                        (_SHORT_PARAGRAPHS[1], "paragraph"),
                        (_MEDIUM_PARAGRAPHS[2], "paragraph"),
                        (_LONG_PARAGRAPH, "paragraph"),
                    ],
                },
                {
                    "chapter_id": "bells-02",
                    "title": "The Wet Season",
                    "paragraphs": [
                        (_SHORT_PARAGRAPHS[5], "paragraph"),
                        (_MEDIUM_PARAGRAPHS[4], "paragraph"),
                        (_LONG_PARAGRAPH, "paragraph"),
                    ],
                },
                {
                    "chapter_id": "bells-03",
                    "title": "What the Tide Took",
                    "paragraphs": [
                        (_MEDIUM_PARAGRAPHS[5], "paragraph"),
                        (_SHORT_PARAGRAPHS[6], "paragraph"),
                        (_SHORT_PARAGRAPHS[7], "paragraph"),
                        (_LONG_PARAGRAPH, "paragraph"),
                    ],
                },
            ],
        },
    ]


def build_synthetic_corpus(
    root: Union[Path, str],
    book_specs: Optional[Sequence[Dict[str, Any]]] = None,
) -> Path:
    """Write processed books and a manifest under ``root`` and return ``root``."""
    corpus = Path(root)
    processed = corpus / "processed"
    metadata = corpus / "metadata"
    processed.mkdir(parents=True, exist_ok=True)
    metadata.mkdir(parents=True, exist_ok=True)
    specs = list(book_specs) if book_specs is not None else _book_specs()

    manifest_books: List[Dict[str, Any]] = []
    for spec in specs:
        book_id = spec["book_id"]
        chapters = []
        paragraph_count = 0
        for chapter_index, chapter in enumerate(spec["chapters"]):
            paragraphs = []
            for paragraph_index, (text, kind) in enumerate(chapter["paragraphs"]):
                paragraphs.append(
                    {
                        "paragraph_id": "p-{:02d}".format(paragraph_index + 1),
                        "kind": kind,
                        "raw_text": text,
                        "text": text,
                    }
                )
            paragraph_count += len(paragraphs)
            chapters.append(
                {
                    "chapter_index": chapter_index,
                    "chapter_id": chapter["chapter_id"],
                    "title": chapter["title"],
                    "headings": [chapter["title"]],
                    "paragraphs": paragraphs,
                }
            )
        payload = {
            "schema_version": 1,
            "book_id": book_id,
            "metadata": {
                "title": spec["title"],
                "author": spec.get("author", "Synthetic Author"),
                "language": "en",
            },
            "source": {
                "filename": "{}.epub".format(book_id),
                "sha256": _digest("source:" + book_id),
            },
            "chapters": chapters,
            "statistics": {
                "chapter_count": len(chapters),
                "paragraph_count": paragraph_count,
            },
        }
        filename = "{}.json".format(book_id)
        (processed / filename).write_text(
            json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
        )
        manifest_books.append(
            {
                "book_id": book_id,
                "title": spec["title"],
                "processed_filename": "processed/{}".format(filename),
                "source_sha256": payload["source"]["sha256"],
                "chapter_count": len(chapters),
                "paragraph_count": paragraph_count,
            }
        )

    manifest = {
        "schema_version": 1,
        "books": manifest_books,
    }
    (metadata / "books.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return corpus


def _random_word(rng: random.Random, minimum: int = 3, maximum: int = 9) -> str:
    return "".join(
        rng.choice(string.ascii_lowercase)
        for _ in range(rng.randint(minimum, maximum))
    )


def build_synthetic_bpe_2048(
    path: Union[Path, str], seed: int = 2026, target_vocab_size: int = 2048
) -> Path:
    """Train and save a deterministic BPE tokenizer for tests."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    paragraphs = []
    for _ in range(420):
        words = [_random_word(rng) for _ in range(18)]
        paragraphs.append(" ".join(words) + ".")
    tokenizer, report = train_bpe(
        paragraphs, target_vocab_size=target_vocab_size, min_frequency=1
    )
    if tokenizer.vocab_size != target_vocab_size:
        raise AssertionError(
            "Synthetic tokenizer stopped at vocabulary {} ({}) instead of {}.".format(
                tokenizer.vocab_size,
                report.get("stopping_reason"),
                target_vocab_size,
            )
        )
    save_tokenizer(tokenizer, destination)
    return destination
