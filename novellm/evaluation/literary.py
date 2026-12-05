"""Literary language evaluation and memorization checks for NovelLM (M3.6).

Provides reproducible qualitative prompt suites, lexical diversity and
repetition metrics, and n-gram memorization checks against reference text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class LiteraryPrompt:
    """A fixed prompt for reproducible literary generation evaluation."""

    name: str
    category: str
    prompt: str


FIXED_LITERARY_PROMPTS: Tuple[LiteraryPrompt, ...] = (
    LiteraryPrompt(
        name="short_continuation",
        category="short_continuation",
        prompt="The rain fell steadily against the windowpane as",
    ),
    LiteraryPrompt(
        name="longer_continuation",
        category="longer_continuation",
        prompt=(
            "For three days the old lighthouse had stood dark above the harbor. "
            "Now, as the evening tide crept over the stones, Mara climbed the "
            "winding stairs with a single lantern in her hand."
        ),
    ),
    LiteraryPrompt(
        name="dialogue",
        category="dialogue",
        prompt='"You knew he would not return before winter," she said quietly. "',
    ),
    LiteraryPrompt(
        name="descriptive_prose",
        category="descriptive_prose",
        prompt="Across the valley, the pine ridges darkened into violet shadow,",
    ),
    LiteraryPrompt(
        name="scene_transition",
        category="scene_transition",
        prompt="By dawn, the camp had emptied. Only ashes and wheel tracks remained.",
    ),
)

_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_SENTENCE_END_RE = re.compile(r"[.!?](?:\s|$|\"|')")


def tokenize_words(text: str) -> List[str]:
    """Extract lowercase word tokens for surface-level prose metrics."""
    return [match.group(0).lower() for match in _WORD_RE.finditer(text)]


def _ngrams(tokens: Sequence[str], n: int) -> List[Tuple[str, ...]]:
    if n < 1:
        raise ValueError("n must be >= 1.")
    if len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def distinct_ngram_ratio(tokens: Sequence[str], n: int) -> float:
    """Return the ratio of unique n-grams to total n-grams (0.0 if empty)."""
    grams = _ngrams(tokens, n)
    if not grams:
        return 0.0
    return float(len(set(grams))) / float(len(grams))


def repeated_ngram_rate(tokens: Sequence[str], n: int) -> float:
    """Return the fraction of n-grams that are duplicates of earlier n-grams."""
    grams = _ngrams(tokens, n)
    if not grams:
        return 0.0
    return 1.0 - (float(len(set(grams))) / float(len(grams)))


def ngram_overlap_rate(
    generated_tokens: Sequence[str],
    reference_tokens: Sequence[str],
    n: int = 6,
) -> float:
    """Return fraction of generated n-grams that appear verbatim in reference."""
    gen_grams = _ngrams(generated_tokens, n)
    if not gen_grams:
        return 0.0
    ref_set = set(_ngrams(reference_tokens, n))
    if not ref_set:
        return 0.0
    hits = sum(1 for gram in gen_grams if gram in ref_set)
    return float(hits) / float(len(gen_grams))


def evaluate_generated_text(
    text: str,
    *,
    reference_text: Optional[str] = None,
    memorization_n: int = 6,
) -> Dict[str, float]:
    """Compute surface-level literary quality and memorization metrics."""
    words = tokenize_words(text)
    metrics: Dict[str, float] = {
        "char_count": float(len(text)),
        "word_count": float(len(words)),
        "sentence_endings": float(len(_SENTENCE_END_RE.findall(text))),
        "distinct_1": distinct_ngram_ratio(words, 1),
        "distinct_2": distinct_ngram_ratio(words, 2),
        "distinct_3": distinct_ngram_ratio(words, 3),
        "repeated_3gram_rate": repeated_ngram_rate(words, 3),
    }
    if reference_text is not None:
        ref_words = tokenize_words(reference_text)
        metrics["memorization_overlap"] = ngram_overlap_rate(
            words, ref_words, n=memorization_n
        )
    return metrics
