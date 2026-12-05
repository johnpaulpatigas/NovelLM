"""Deterministic frequency-based Byte Pair Encoding (BPE) trainer."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import heapq
from pathlib import Path
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from novellm.corpus import default_corpus_dir, load_manifest
from novellm.corpus.io import read_json, sha256_file
from novellm.tokenizer.base import TokenizerError
from novellm.tokenizer.bpe import BPEMerge, BPETokenizer
from novellm.tokenizer.special_tokens import SpecialTokenSet
from novellm.tokenizer.vocabulary import BASE_BYTE_COUNT, ByteVocabulary

ALGORITHM_VERSION = "novellm-bpe-v1"


@dataclass(frozen=True)
class BPETrainingConfig:
    """Configuration for deterministic BPE merge learning."""

    target_vocab_size: int
    min_frequency: int = 2
    algorithm_version: str = ALGORITHM_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.target_vocab_size, int) or isinstance(
            self.target_vocab_size, bool
        ):
            raise TypeError("target_vocab_size must be an integer.")
        if not isinstance(self.min_frequency, int) or isinstance(
            self.min_frequency, bool
        ):
            raise TypeError("min_frequency must be an integer.")
        if self.min_frequency < 1:
            raise ValueError("min_frequency must be at least 1.")


def _count_pairs(seq: Sequence[int]) -> Counter:
    counts: Counter = Counter()
    for i in range(len(seq) - 1):
        counts[(seq[i], seq[i + 1])] += 1
    return counts


def _merge_sequence(
    seq: List[int], left_id: int, right_id: int, new_id: int
) -> List[int]:
    merged: List[int] = []
    i = 0
    n = len(seq)
    while i < n:
        if i + 1 < n and seq[i] == left_id and seq[i + 1] == right_id:
            merged.append(new_id)
            i += 2
        else:
            merged.append(seq[i])
            i += 1
    return merged


def train_bpe(
    paragraphs: Iterable[str],
    target_vocab_size: int,
    min_frequency: int = 2,
    special_tokens: Optional[SpecialTokenSet] = None,
    corpus_provenance: Optional[Dict[str, Any]] = None,
) -> Tuple[BPETokenizer, Dict[str, Any]]:
    """Train a byte-level BPE tokenizer from independent paragraph sequences.

    Each paragraph is encoded to UTF-8 bytes independently so merges never
    cross paragraph, chapter, or book boundaries.
    """
    config = BPETrainingConfig(
        target_vocab_size=target_vocab_size,
        min_frequency=min_frequency,
    )
    specials = special_tokens if special_tokens is not None else SpecialTokenSet.default()
    base_vocab = ByteVocabulary()
    base_and_special = BASE_BYTE_COUNT + specials.size
    if config.target_vocab_size < base_and_special:
        raise TokenizerError(
            "target_vocab_size ({}) must be at least {} (256 bytes + {} special tokens).".format(
                config.target_vocab_size, base_and_special, specials.size
            )
        )

    max_merges = config.target_vocab_size - base_and_special
    start_time = time.perf_counter()

    # Deduplicate identical paragraphs while preserving multiplicity.
    unique_seq_counts: Dict[bytes, int] = Counter()
    paragraph_count = 0
    initial_bytes = 0
    for paragraph in paragraphs:
        if not isinstance(paragraph, str):
            raise TypeError(
                "Training paragraphs must be strings; got {!r}.".format(
                    type(paragraph).__name__
                )
            )
        paragraph_count += 1
        try:
            encoded = paragraph.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise TokenizerError(
                "Training paragraph contains invalid UTF-8: {!r}.".format(exc)
            ) from exc
        initial_bytes += len(encoded)
        if len(encoded) >= 2:
            unique_seq_counts[encoded] += 1

    sequences: List[List[int]] = []
    seq_counts: List[int] = []
    for raw_bytes, count in unique_seq_counts.items():
        sequences.append(list(raw_bytes))
        seq_counts.append(count)

    pair_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    pair_to_seqs: Dict[Tuple[int, int], Set[int]] = defaultdict(set)

    for seq_idx, seq in enumerate(sequences):
        mult = seq_counts[seq_idx]
        for pair, occ in _count_pairs(seq).items():
            pair_counts[pair] += occ * mult
            pair_to_seqs[pair].add(seq_idx)

    # Max-heap via (-count, left_id, right_id): highest count first,
    # then smallest (left_id, right_id) for deterministic tie-breaking.
    heap: List[Tuple[int, int, int]] = []
    for (left_id, right_id), count in pair_counts.items():
        if count >= config.min_frequency:
            heapq.heappush(heap, (-count, left_id, right_id))

    id_to_bytes: Dict[int, bytes] = dict(base_vocab.id_to_token)
    merges: List[BPEMerge] = []
    stopping_reason = "target_vocab_reached" if max_merges == 0 else "no_eligible_pairs"

    for rank in range(max_merges):
        selected: Optional[Tuple[int, int, int]] = None
        while heap:
            neg_count, left_id, right_id = heapq.heappop(heap)
            count = -neg_count
            if count < config.min_frequency:
                continue
            current = pair_counts.get((left_id, right_id), 0)
            if current == count:
                selected = (count, left_id, right_id)
                break

        if selected is None:
            stopping_reason = "no_eligible_pairs"
            break

        freq, left_id, right_id = selected
        new_id = base_and_special + rank
        merged_bytes = id_to_bytes[left_id] + id_to_bytes[right_id]
        id_to_bytes[new_id] = merged_bytes
        merges.append(
            BPEMerge(
                rank=rank,
                left_id=left_id,
                right_id=right_id,
                result_id=new_id,
                merged_bytes=merged_bytes,
                frequency=freq,
            )
        )

        affected = list(pair_to_seqs.get((left_id, right_id), ()))
        dirty_pairs: Set[Tuple[int, int]] = set()
        for seq_idx in affected:
            old_seq = sequences[seq_idx]
            mult = seq_counts[seq_idx]
            old_pairs = _count_pairs(old_seq)
            new_seq = _merge_sequence(old_seq, left_id, right_id, new_id)
            sequences[seq_idx] = new_seq
            new_pairs = _count_pairs(new_seq)

            for pair, occ in old_pairs.items():
                if pair not in new_pairs:
                    pair_to_seqs[pair].discard(seq_idx)
                delta = occ - new_pairs.get(pair, 0)
                if delta != 0:
                    pair_counts[pair] -= delta * mult
                    if pair_counts[pair] <= 0:
                        pair_counts.pop(pair, None)
                    else:
                        dirty_pairs.add(pair)

            for pair, occ in new_pairs.items():
                if pair not in old_pairs:
                    pair_to_seqs[pair].add(seq_idx)
                    pair_counts[pair] += occ * mult
                    dirty_pairs.add(pair)

        pair_counts.pop((left_id, right_id), None)
        pair_to_seqs.pop((left_id, right_id), None)

        for pair in dirty_pairs:
            updated_count = pair_counts.get(pair, 0)
            if updated_count >= config.min_frequency:
                heapq.heappush(heap, (-updated_count, pair[0], pair[1]))

        if rank + 1 == max_merges:
            stopping_reason = "target_vocab_reached"

    duration_seconds = round(time.perf_counter() - start_time, 6)

    # Compute final token counts across all sequences (including length < 2).
    total_tokens = 0
    for seq_idx, seq in enumerate(sequences):
        total_tokens += len(seq) * seq_counts[seq_idx]
    # Add paragraphs of length 0 or 1 that were not in `sequences`.
    for raw_bytes, count in unique_seq_counts.items():
        if len(raw_bytes) < 2:
            total_tokens += len(raw_bytes) * count
    # Also account for length-1 paragraphs (unique_seq_counts only had len >= 2).
    # Wait: paragraphs of length 1 were skipped from unique_seq_counts!
    # Let's compute exact total_tokens from initial_bytes and merges? No, even simpler:
    # Each merge of (a, b) -> c reduces total_tokens by `freq`!
    total_tokens = initial_bytes - sum(m.frequency for m in merges)

    avg_tokens_per_paragraph = (
        round(total_tokens / paragraph_count, 4) if paragraph_count else 0.0
    )
    avg_bytes_per_token = (
        round(initial_bytes / total_tokens, 4) if total_tokens else 0.0
    )

    most_frequent_merges = [
        {
            "rank": m.rank,
            "result_id": m.result_id,
            "bytes_hex": m.merged_bytes.hex(),
            "text_preview": m.merged_bytes.decode("utf-8", errors="replace"),
            "frequency": m.frequency,
        }
        for m in merges[:20]
    ]

    training_config_dict: Dict[str, Any] = {
        "algorithm_version": config.algorithm_version,
        "target_vocab_size": config.target_vocab_size,
        "min_frequency": config.min_frequency,
        "tie_breaking": "lexicographic_token_id_pair",
        "boundary_policy": "paragraph_independent",
    }

    report: Dict[str, Any] = {
        "algorithm_version": config.algorithm_version,
        "target_vocab_size": config.target_vocab_size,
        "actual_vocab_size": base_and_special + len(merges),
        "learned_merges": len(merges),
        "min_frequency": config.min_frequency,
        "initial_corpus_bytes": initial_bytes,
        "training_paragraphs": paragraph_count,
        "total_tokens": total_tokens,
        "avg_tokens_per_paragraph": avg_tokens_per_paragraph,
        "avg_bytes_per_token": avg_bytes_per_token,
        "stopping_reason": stopping_reason,
        "training_duration_seconds": duration_seconds,
        "most_frequent_learned_tokens": most_frequent_merges,
    }
    if corpus_provenance is not None:
        report.update(corpus_provenance)

    tokenizer = BPETokenizer(
        merges=merges,
        vocabulary=base_vocab,
        special_tokens=specials,
        target_vocab_size=config.target_vocab_size,
        training_config=training_config_dict,
        corpus_provenance=corpus_provenance,
        training_stats={
            "initial_corpus_bytes": initial_bytes,
            "training_paragraphs": paragraph_count,
            "total_tokens": total_tokens,
            "avg_tokens_per_paragraph": avg_tokens_per_paragraph,
            "avg_bytes_per_token": avg_bytes_per_token,
            "stopping_reason": stopping_reason,
        },
    )
    return tokenizer, report


def load_corpus_paragraphs(
    corpus_dir: Optional[Path] = None,
    book_ids: Optional[Sequence[str]] = None,
) -> Tuple[List[str], Dict[str, Any]]:
    """Load validated processed books from the M2.2 corpus and return narrative paragraphs + provenance."""
    root = corpus_dir if corpus_dir is not None else default_corpus_dir()
    manifest = load_manifest(root)
    manifest_books_list = manifest.get("books", [])
    if not manifest_books_list:
        raise TokenizerError(
            "No processed books found in corpus manifest at {}.".format(root)
        )
    manifest_books = {entry["book_id"]: entry for entry in manifest_books_list}

    selected_ids = sorted(book_ids) if book_ids is not None else sorted(manifest_books.keys())
    paragraphs: List[str] = []
    source_hashes: Dict[str, str] = {}
    book_titles: Dict[str, Optional[str]] = {}
    included_narrative_chapters = 0
    excluded_role_counts: Dict[str, int] = {
        "structural": 0,
        "supplementary": 0,
        "unknown": 0,
    }

    for book_id in selected_ids:
        entry = manifest_books.get(book_id)
        if entry is None:
            raise TokenizerError(
                "Requested book_id {!r} not found in corpus manifest.".format(book_id)
            )
        processed_rel = entry.get("processed_filename")
        if not processed_rel:
            raise TokenizerError(
                "Book {!r} has no processed_filename in manifest.".format(book_id)
            )
        processed_path = root / processed_rel
        if not processed_path.exists():
            raise TokenizerError(
                "Processed book file missing: {}.".format(processed_path)
            )
        book = read_json(processed_path)
        source_info = book["source"]
        raw_path = root / "raw" / source_info["filename"]
        if raw_path.exists():
            actual_hash = sha256_file(raw_path)
            if actual_hash != source_info["sha256"]:
                raise TokenizerError(
                    "Source SHA-256 mismatch for {}: expected {}, got {}.".format(
                        source_info["filename"], source_info["sha256"], actual_hash
                    )
                )
        source_hashes[book["book_id"]] = source_info["sha256"]
        book_titles[book["book_id"]] = book["metadata"].get("title")
        for chapter in book["chapters"]:
            content_role = chapter.get("content_role", "narrative")
            if content_role != "narrative":
                role_key = str(content_role)
                excluded_role_counts[role_key] = excluded_role_counts.get(role_key, 0) + 1
                continue
            included_narrative_chapters += 1
            for paragraph in chapter["paragraphs"]:
                paragraphs.append(paragraph["text"])

    provenance: Dict[str, Any] = {
        "source_books": len(selected_ids),
        "source_book_ids": selected_ids,
        "source_sha256_hashes": source_hashes,
        "source_book_titles": book_titles,
        "content_role_filter": "narrative_only",
        "included_narrative_chapters": included_narrative_chapters,
        "excluded_chapters": sum(excluded_role_counts.values()),
        "excluded_chapters_by_role": excluded_role_counts,
        "used_paragraphs": len(paragraphs),
    }
    return paragraphs, provenance


def train_bpe_from_corpus(
    corpus_dir: Optional[Path] = None,
    target_vocab_size: int = 512,
    min_frequency: int = 2,
    book_ids: Optional[Sequence[str]] = None,
) -> Tuple[BPETokenizer, Dict[str, Any]]:
    """Train a BPE tokenizer from the M2.2 processed corpus."""
    paragraphs, provenance = load_corpus_paragraphs(
        corpus_dir=corpus_dir, book_ids=book_ids
    )
    return train_bpe(
        paragraphs=paragraphs,
        target_vocab_size=target_vocab_size,
        min_frequency=min_frequency,
        corpus_provenance=provenance,
    )
