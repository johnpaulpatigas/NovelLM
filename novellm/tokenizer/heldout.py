"""Book-level held-out evaluation, serialization verification, and literary fixtures."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import statistics
import tempfile
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from novellm.corpus import load_manifest, load_processed_books
from novellm.tokenizer.base import ByteTokenizer
from novellm.tokenizer.bpe import BPETokenizer
from novellm.tokenizer.bpe_trainer import ALGORITHM_VERSION, train_bpe
from novellm.tokenizer.serialization import (
    TokenizerFormatError,
    load_tokenizer,
    save_tokenizer,
)
from novellm.tokenizer.vocabulary import BASE_BYTE_COUNT


EXPANDED_LITERARY_FIXTURES: Tuple[Tuple[str, str], ...] = (
    (
        "dialogue_heavy",
        '“You’re late,” Mara said. “I waited by the east gate.”\n'
        '“The bridge was out,” Julian replied. “We had to cross at the mill.”',
    ),
    (
        "dialogue_attribution",
        '“Not yet,” Marcus said, glancing toward the rain-streaked window as thunder rolled.',
    ),
    (
        "contractions",
        "We've shouldn't wouldn't they're I'd you'll it's can't won't.",
    ),
    (
        "possessives",
        "Elena's notebook, the travellers' lanterns, Charles's coat, the children's laughter.",
    ),
    (
        "long_descriptive",
        "Amber light spilled across the wet cobblestones, softening the sharp edges of the "
        "narrow alley where iron lanterns swayed in the salt-heavy breeze from the harbor, "
        "casting long, trembling shadows against the weathered limestone walls of the old "
        "apothecary.",
    ),
    ("short_paragraph", "She turned the key."),
    ("fictional_names", "Vaelen, Seraphina Kestrel, Lord Oakhaven, and Magister Thorne"),
    ("uncommon_vocab", "chiaroscuro, crepuscular, palimpsest, susurrus, petrichor"),
    ("invented_words", "aetherweave, starbounder, glimmerglass, voidtouched"),
    ("chapter_heading", "Chapter XII: The Observatory at Midnight"),
    ("scene_break", "* * *"),
    ("punctuation_heavy", "Wait—what? No... impossible! (Or was it?!) [See note #4.]"),
    ("curly_quotes", "“That’s ‘impossible,’” she murmured, “isn’t it?”"),
    ("em_dashes", "The door opened—slowly, reluctantly—revealing nothing at all."),
    ("ellipses", "He hesitated… then stepped forward… into the dark."),
    ("repeated_words", "Knock, knock, knock. Step by step, mile after mile, on and on."),
    ("unusual_capitalization", "THE DOOR WAS LOCKED. McAllister stared at iPad-like runes."),
    ("long_whitespace", "First    column\t\tsecond    column        end."),
)


@dataclass(frozen=True)
class BookParagraphExtractionResult:
    """Extracted narrative paragraphs and chapter role counts for a processed book."""

    paragraphs: List[str]
    total_chapters: int
    included_chapters: int
    excluded_chapters: int
    excluded_chapters_by_role: Dict[str, int]
    paragraph_count: int


def extract_book_paragraphs_with_stats(
    book_record: Dict[str, Any],
) -> BookParagraphExtractionResult:
    """Extract narrative paragraphs in chapter order with role-filtering statistics."""
    paragraphs: List[str] = []
    chapters = book_record.get("chapters", [])
    included_chapters = 0
    excluded_by_role: Counter = Counter()

    for chapter in chapters:
        role = chapter.get("content_role", "narrative")
        if role != "narrative":
            excluded_by_role[str(role)] += 1
            continue
        included_chapters += 1
        for paragraph in chapter.get("paragraphs", []):
            if isinstance(paragraph, dict):
                paragraphs.append(paragraph["text"])
            else:
                paragraphs.append(paragraph)

    excluded_chapters = sum(excluded_by_role.values())
    return BookParagraphExtractionResult(
        paragraphs=paragraphs,
        total_chapters=len(chapters),
        included_chapters=included_chapters,
        excluded_chapters=excluded_chapters,
        excluded_chapters_by_role=dict(sorted(excluded_by_role.items())),
        paragraph_count=len(paragraphs),
    )


def extract_book_paragraphs(book_record: Dict[str, Any]) -> Tuple[List[str], int, int]:
    """Extract narrative paragraphs in chapter order from a processed book record."""
    result = extract_book_paragraphs_with_stats(book_record)
    return result.paragraphs, result.included_chapters, result.paragraph_count


def evaluate_tokenizer_detailed(
    tokenizer: Union[ByteTokenizer, BPETokenizer],
    paragraphs: Sequence[str],
) -> Dict[str, Any]:
    """Evaluate a tokenizer on paragraphs with detailed efficiency, utilization, and exactness."""
    start = time.perf_counter()
    token_counts: Counter = Counter()
    total_tokens = 0
    total_bytes = 0
    multi_byte_token_bytes = 0
    round_trip_failures = 0

    special_ids = {s.id for s in tokenizer.special_tokens.tokens}
    is_bpe = isinstance(tokenizer, BPETokenizer)
    learned_ids = (
        {
            tid
            for tid in tokenizer.id_to_token
            if tid >= BASE_BYTE_COUNT and tid not in special_ids
        }
        if is_bpe
        else set()
    )

    for paragraph in paragraphs:
        encoded = tokenizer.encode(paragraph)
        decoded = tokenizer.decode(encoded)
        if decoded != paragraph:
            round_trip_failures += 1
        total_tokens += len(encoded)
        total_bytes += len(paragraph.encode("utf-8"))
        token_counts.update(encoded)

    elapsed = time.perf_counter() - start

    for tid, freq in token_counts.items():
        tok = tokenizer.id_to_token.get(tid)
        if isinstance(tok, bytes) and len(tok) > 1:
            multi_byte_token_bytes += len(tok) * freq

    paragraph_count = len(paragraphs)
    avg_tokens_per_paragraph = (
        round(total_tokens / paragraph_count, 4) if paragraph_count else 0.0
    )
    avg_bytes_per_token = round(total_bytes / total_tokens, 4) if total_tokens else 0.0
    compression_ratio = round(total_bytes / total_tokens, 4) if total_tokens else 0.0
    token_reduction_pct = (
        round(100.0 * (1.0 - (total_tokens / total_bytes)), 2) if total_bytes else 0.0
    )
    pct_bytes_multi_byte = (
        round(100.0 * multi_byte_token_bytes / total_bytes, 2) if total_bytes else 0.0
    )

    learned_vocab_size = len(learned_ids)
    used_learned_ids = {tid for tid in token_counts if tid in learned_ids}
    learned_tokens_used = len(used_learned_ids)
    learned_vocab_utilization_pct = (
        round(100.0 * learned_tokens_used / learned_vocab_size, 2)
        if learned_vocab_size
        else 0.0
    )

    most_frequent_learned: List[Dict[str, Any]] = []
    learned_counts = Counter(
        {tid: freq for tid, freq in token_counts.items() if tid in learned_ids}
    )
    for tid, freq in learned_counts.most_common(15):
        tok = tokenizer.id_to_token[tid]
        assert isinstance(tok, bytes)
        most_frequent_learned.append(
            {
                "token_id": tid,
                "frequency": freq,
                "byte_length": len(tok),
                "bytes_hex": tok.hex(),
                "text_preview": tok.decode("utf-8", errors="replace"),
            }
        )

    return {
        "tokenizer_type": tokenizer.tokenizer_type,
        "vocab_size": tokenizer.vocab_size,
        "base_vocab_size": BASE_BYTE_COUNT,
        "special_token_count": len(special_ids),
        "learned_vocab_size": learned_vocab_size,
        "paragraphs": paragraph_count,
        "total_bytes": total_bytes,
        "total_tokens": total_tokens,
        "avg_tokens_per_paragraph": avg_tokens_per_paragraph,
        "avg_bytes_per_token": avg_bytes_per_token,
        "compression_ratio_vs_byte": compression_ratio,
        "token_count_reduction_pct": token_reduction_pct,
        "learned_tokens_used": learned_tokens_used,
        "learned_vocab_utilization_pct": learned_vocab_utilization_pct,
        "unused_learned_tokens_count": learned_vocab_size - learned_tokens_used,
        "multi_byte_token_bytes": multi_byte_token_bytes,
        "pct_bytes_in_multi_byte_tokens": pct_bytes_multi_byte,
        "most_frequent_learned_tokens": most_frequent_learned,
        "round_trip_failures": round_trip_failures,
        "evaluation_duration_seconds": round(elapsed, 4),
    }


def compute_generalization_metrics(
    train_metrics: Dict[str, Any],
    eval_metrics: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare training and held-out metrics to quantify generalization."""
    train_comp = float(train_metrics["compression_ratio_vs_byte"])
    eval_comp = float(eval_metrics["compression_ratio_vs_byte"])
    diff = round(train_comp - eval_comp, 4)
    rel_deg = round(100.0 * diff / train_comp, 2) if train_comp > 0 else 0.0
    return {
        "training_compression": train_comp,
        "held_out_compression": eval_comp,
        "compression_difference": diff,
        "relative_compression_degradation_pct": rel_deg,
        "held_out_learned_token_utilization_pct": eval_metrics[
            "learned_vocab_utilization_pct"
        ],
        "held_out_pct_bytes_in_multi_byte_tokens": eval_metrics[
            "pct_bytes_in_multi_byte_tokens"
        ],
    }


def verify_serialization_consistency(
    tokenizer: BPETokenizer,
    sample_paragraphs: Sequence[str],
    work_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Save, reload, and verify all invariants and SHA-256 integrity of a BPE tokenizer."""
    with tempfile.TemporaryDirectory(dir=work_dir) as tmp:
        path = Path(tmp) / "verify_tok.json"
        save_tokenizer(tokenizer, path)
        reloaded = load_tokenizer(path)
        assert isinstance(reloaded, BPETokenizer)

        vocab_preserved = reloaded.vocab_size == tokenizer.vocab_size
        specials_preserved = (
            {s.token: s.id for s in reloaded.special_tokens.tokens}
            == {s.token: s.id for s in tokenizer.special_tokens.tokens}
        )
        merges_preserved = reloaded.merges == tokenizer.merges
        config_preserved = reloaded.training_config == tokenizer.training_config
        provenance_preserved = reloaded.corpus_provenance == tokenizer.corpus_provenance

        encode_identical = True
        decode_identical = True
        for p in sample_paragraphs:
            enc1 = tokenizer.encode(p)
            enc2 = reloaded.encode(p)
            if enc1 != enc2:
                encode_identical = False
                break
            if tokenizer.decode(enc1) != reloaded.decode(enc2):
                decode_identical = False
                break

        # Verify SHA-256 integrity check rejects tampered files
        tampered_path = Path(tmp) / "tampered_tok.json"
        raw_text = path.read_text(encoding="utf-8")
        tampered_path.write_text(
            raw_text.replace(
                f'"vocab_size": {tokenizer.vocab_size}',
                f'"vocab_size": {tokenizer.vocab_size + 1}',
            ),
            encoding="utf-8",
        )
        sha256_rejected_tamper = False
        try:
            load_tokenizer(tampered_path)
        except TokenizerFormatError:
            sha256_rejected_tamper = True

    all_passed = all(
        [
            vocab_preserved,
            specials_preserved,
            merges_preserved,
            config_preserved,
            provenance_preserved,
            encode_identical,
            decode_identical,
            sha256_rejected_tamper,
        ]
    )
    return {
        "passed": all_passed,
        "vocab_size_preserved": vocab_preserved,
        "special_tokens_preserved": specials_preserved,
        "merges_preserved": merges_preserved,
        "training_config_preserved": config_preserved,
        "corpus_provenance_preserved": provenance_preserved,
        "encode_identical": encode_identical,
        "decode_identical": decode_identical,
        "sha256_integrity_verified": sha256_rejected_tamper,
    }


def evaluate_literary_fixtures(
    tokenizers: Sequence[Tuple[str, Union[ByteTokenizer, BPETokenizer]]],
    fixtures: Sequence[Tuple[str, str]] = EXPANDED_LITERARY_FIXTURES,
) -> Dict[str, Any]:
    """Evaluate tokenizers across all synthetic English literary fixtures."""
    results: Dict[str, Any] = {}
    for label, text in fixtures:
        byte_len = len(text.encode("utf-8"))
        tok_results: Dict[str, Any] = {}
        for name, tok in tokenizers:
            enc = tok.encode(text)
            dec = tok.decode(enc)
            tok_len = len(enc)
            tok_results[name] = {
                "token_count": tok_len,
                "compression_ratio": round(byte_len / tok_len, 4) if tok_len else 0.0,
                "round_trip_exact": dec == text,
            }
        results[label] = {
            "byte_length": byte_len,
            "tokenizers": tok_results,
        }
    return results


def run_heldout_experiment(
    experiment_name: str,
    train_book: Dict[str, Any],
    eval_book: Dict[str, Any],
    vocab_sizes: Sequence[int],
    output_tokenizer_dir: Optional[Path] = None,
    min_frequency: int = 2,
) -> Dict[str, Any]:
    """Run a single-direction book-level held-out BPE evaluation."""
    train_paragraphs, train_chapters, train_para_count = extract_book_paragraphs(train_book)
    eval_paragraphs, eval_chapters, eval_para_count = extract_book_paragraphs(eval_book)

    baseline = ByteTokenizer()
    baseline_train = evaluate_tokenizer_detailed(baseline, train_paragraphs)
    baseline_eval = evaluate_tokenizer_detailed(baseline, eval_paragraphs)

    train_meta = {
        "book_id": train_book["book_id"],
        "source_sha256": train_book.get("source_sha256", ""),
        "chapter_count": train_chapters,
        "paragraph_count": train_para_count,
    }
    eval_meta = {
        "book_id": eval_book["book_id"],
        "source_sha256": eval_book.get("source_sha256", ""),
        "chapter_count": eval_chapters,
        "paragraph_count": eval_para_count,
    }

    runs: List[Dict[str, Any]] = []
    trained_tokenizers: List[Tuple[str, BPETokenizer]] = []

    for target_vocab in vocab_sizes:
        provenance = {
            "experiment": experiment_name,
            "training_book_id": train_meta["book_id"],
            "training_source_sha256": train_meta["source_sha256"],
            "training_paragraph_count": train_para_count,
        }
        tok, train_report = train_bpe(
            paragraphs=train_paragraphs,
            target_vocab_size=target_vocab,
            min_frequency=min_frequency,
            corpus_provenance=provenance,
        )

        saved_path: Optional[str] = None
        if output_tokenizer_dir is not None:
            output_tokenizer_dir.mkdir(parents=True, exist_ok=True)
            out_file = output_tokenizer_dir / f"{experiment_name.lower()}-bpe-{target_vocab}.json"
            save_tokenizer(tok, out_file)
            saved_path = str(out_file)

        serialization_check = verify_serialization_consistency(
            tok, eval_paragraphs[:25]
        )

        in_sample_metrics = evaluate_tokenizer_detailed(tok, train_paragraphs)
        held_out_metrics = evaluate_tokenizer_detailed(tok, eval_paragraphs)
        generalization = compute_generalization_metrics(
            in_sample_metrics, held_out_metrics
        )

        trained_tokenizers.append((f"bpe-{target_vocab}", tok))

        runs.append(
            {
                "requested_vocab_size": target_vocab,
                "actual_vocab_size": tok.vocab_size,
                "learned_merge_count": len(tok.merges),
                "min_frequency": min_frequency,
                "algorithm_version": ALGORITHM_VERSION,
                "stopping_reason": train_report.get("stopping_reason", ""),
                "training_duration_seconds": train_report.get("duration_seconds", 0.0),
                "saved_tokenizer_path": saved_path,
                "serialization_verification": serialization_check,
                "in_sample_metrics": in_sample_metrics,
                "held_out_metrics": held_out_metrics,
                "generalization": generalization,
            }
        )

    return {
        "experiment": experiment_name,
        "training_book": train_meta,
        "evaluation_book": eval_meta,
        "baseline": {
            "in_sample": baseline_train,
            "held_out": baseline_eval,
        },
        "runs": runs,
    }


def load_books_for_heldout(
    corpus_dir: Path,
) -> List[Dict[str, Any]]:
    """Load processed books using M2.2 corpus APIs."""
    return load_processed_books(corpus_dir)


def _merge_role_counts(
    stats_list: Sequence[BookParagraphExtractionResult],
) -> Dict[str, int]:
    """Sum excluded chapter counts by role across multiple books."""
    merged: Counter = Counter()
    for stats in stats_list:
        merged.update(stats.excluded_chapters_by_role)
    return dict(sorted(merged.items()))


def run_leave_one_book_out_experiment(
    eval_book: Dict[str, Any],
    train_books: Sequence[Dict[str, Any]],
    vocab_sizes: Sequence[int],
    output_tokenizer_dir: Optional[Path] = None,
    min_frequency: int = 2,
    overwrite: bool = False,
    progress_callback: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run a single leave-one-book-out BPE evaluation for one held-out book."""
    eval_book_id = str(eval_book["book_id"])
    experiment_name = f"heldout-{eval_book_id}"

    eval_stats = extract_book_paragraphs_with_stats(eval_book)
    train_stats_list = [extract_book_paragraphs_with_stats(b) for b in train_books]

    train_paragraphs: List[str] = []
    for stats in train_stats_list:
        train_paragraphs.extend(stats.paragraphs)
    eval_paragraphs = eval_stats.paragraphs

    if not train_paragraphs:
        raise ValueError(
            f"No narrative paragraphs found in training books for held-out {eval_book_id}."
        )
    if not eval_paragraphs:
        raise ValueError(
            f"No narrative paragraphs found in held-out book {eval_book_id}."
        )

    baseline = ByteTokenizer()
    baseline_train = evaluate_tokenizer_detailed(baseline, train_paragraphs)
    baseline_eval = evaluate_tokenizer_detailed(baseline, eval_paragraphs)

    train_meta = {
        "book_ids": [str(b["book_id"]) for b in train_books],
        "titles": [str(b.get("title", "")) for b in train_books],
        "source_sha256s": [str(b.get("source_sha256", "")) for b in train_books],
        "total_chapters": sum(s.total_chapters for s in train_stats_list),
        "included_narrative_chapters": sum(s.included_chapters for s in train_stats_list),
        "excluded_chapters": sum(s.excluded_chapters for s in train_stats_list),
        "excluded_chapters_by_role": _merge_role_counts(train_stats_list),
        "paragraph_count": len(train_paragraphs),
    }
    eval_meta = {
        "book_id": eval_book_id,
        "title": str(eval_book.get("title", "")),
        "source_sha256": str(eval_book.get("source_sha256", "")),
        "total_chapters": eval_stats.total_chapters,
        "included_narrative_chapters": eval_stats.included_chapters,
        "excluded_chapters": eval_stats.excluded_chapters,
        "excluded_chapters_by_role": eval_stats.excluded_chapters_by_role,
        "paragraph_count": eval_stats.paragraph_count,
    }

    runs: List[Dict[str, Any]] = []
    for target_vocab in vocab_sizes:
        if progress_callback is not None:
            progress_callback(eval_book_id, target_vocab)

        provenance = {
            "experiment": experiment_name,
            "held_out_book_id": eval_book_id,
            "training_book_ids": train_meta["book_ids"],
            "training_source_sha256s": train_meta["source_sha256s"],
            "training_paragraph_count": len(train_paragraphs),
        }
        tok, train_report = train_bpe(
            paragraphs=train_paragraphs,
            target_vocab_size=target_vocab,
            min_frequency=min_frequency,
            corpus_provenance=provenance,
        )

        saved_path: Optional[str] = None
        if output_tokenizer_dir is not None:
            output_tokenizer_dir.mkdir(parents=True, exist_ok=True)
            out_file = (
                output_tokenizer_dir
                / f"heldout-{eval_book_id}-bpe-{target_vocab}.json"
            )
            if out_file.exists() and not overwrite:
                raise FileExistsError(
                    f"Tokenizer artifact already exists (pass --overwrite to replace): {out_file}"
                )
            save_tokenizer(tok, out_file)
            saved_path = str(out_file)

        serialization_check = verify_serialization_consistency(
            tok, eval_paragraphs[:25]
        )
        in_sample_metrics = evaluate_tokenizer_detailed(tok, train_paragraphs)
        held_out_metrics = evaluate_tokenizer_detailed(tok, eval_paragraphs)
        generalization = compute_generalization_metrics(
            in_sample_metrics, held_out_metrics
        )

        runs.append(
            {
                "requested_vocab_size": target_vocab,
                "actual_vocab_size": tok.vocab_size,
                "learned_merge_count": len(tok.merges),
                "min_frequency": min_frequency,
                "algorithm_version": ALGORITHM_VERSION,
                "stopping_reason": train_report.get("stopping_reason", ""),
                "training_duration_seconds": train_report.get("duration_seconds", 0.0),
                "saved_tokenizer_path": saved_path,
                "serialization_verification": serialization_check,
                "in_sample_metrics": in_sample_metrics,
                "held_out_metrics": held_out_metrics,
                "generalization": generalization,
            }
        )

    return {
        "experiment": experiment_name,
        "status": "completed",
        "training_books": train_meta,
        "evaluation_book": eval_meta,
        "baseline": {
            "in_sample": baseline_train,
            "held_out": baseline_eval,
        },
        "runs": runs,
    }


def _aggregate_vocab_metrics(
    experiments: Sequence[Dict[str, Any]],
    vocab_sizes: Sequence[int],
) -> Dict[str, Any]:
    """Compute byte-weighted aggregate and per-book summary metrics per vocab size."""
    aggregates: Dict[str, Any] = {}
    completed = [exp for exp in experiments if exp.get("status") == "completed"]

    for vocab_size in vocab_sizes:
        total_bytes = 0
        total_tokens = 0
        per_book_bpt: List[float] = []
        round_trip_failures = 0
        serialization_failures = 0

        for exp in completed:
            matching = [
                r for r in exp.get("runs", []) if r.get("requested_vocab_size") == vocab_size
            ]
            if not matching:
                continue
            run = matching[0]
            hm = run["held_out_metrics"]
            total_bytes += int(hm["total_bytes"])
            total_tokens += int(hm["total_tokens"])
            per_book_bpt.append(float(hm["avg_bytes_per_token"]))
            round_trip_failures += int(hm.get("round_trip_failures", 0))
            if not run.get("serialization_verification", {}).get("passed", False):
                serialization_failures += 1

        weighted_bpt = round(total_bytes / total_tokens, 4) if total_tokens else 0.0
        token_reduction_pct = (
            round(100.0 * (1.0 - (total_tokens / total_bytes)), 2) if total_bytes else 0.0
        )
        mean_bpt = round(statistics.mean(per_book_bpt), 4) if per_book_bpt else 0.0
        median_bpt = round(statistics.median(per_book_bpt), 4) if per_book_bpt else 0.0

        aggregates[str(vocab_size)] = {
            "requested_vocab_size": vocab_size,
            "books_evaluated": len(per_book_bpt),
            "total_held_out_bytes": total_bytes,
            "total_held_out_tokens": total_tokens,
            "byte_weighted_bytes_per_token": weighted_bpt,
            "byte_weighted_compression_ratio": weighted_bpt,
            "byte_weighted_token_reduction_pct": token_reduction_pct,
            "mean_per_book_bytes_per_token": mean_bpt,
            "median_per_book_bytes_per_token": median_bpt,
            "total_round_trip_failures": round_trip_failures,
            "serialization_failures": serialization_failures,
        }

    return aggregates


def run_leave_one_book_out_evaluation(
    books: Sequence[Dict[str, Any]],
    vocab_sizes: Sequence[int] = (2048, 4096),
    output_tokenizer_dir: Optional[Path] = None,
    min_frequency: int = 2,
    overwrite: bool = False,
    progress_callback: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run leave-one-book-out BPE evaluation across all processed books."""
    if len(books) < 2:
        raise ValueError("Held-out evaluation requires at least 2 processed books.")

    experiments: List[Dict[str, Any]] = []
    for idx, eval_book in enumerate(books):
        eval_book_id = str(eval_book["book_id"])
        train_books = [b for j, b in enumerate(books) if j != idx]
        try:
            exp = run_leave_one_book_out_experiment(
                eval_book=eval_book,
                train_books=train_books,
                vocab_sizes=vocab_sizes,
                output_tokenizer_dir=output_tokenizer_dir,
                min_frequency=min_frequency,
                overwrite=overwrite,
                progress_callback=progress_callback,
            )
            experiments.append(exp)
        except Exception as exc:
            if isinstance(exc, FileExistsError):
                raise
            experiments.append(
                {
                    "experiment": f"heldout-{eval_book_id}",
                    "status": "failed",
                    "error": str(exc),
                    "evaluation_book": {
                        "book_id": eval_book_id,
                        "title": str(eval_book.get("title", "")),
                        "source_sha256": str(eval_book.get("source_sha256", "")),
                    },
                    "training_books": {
                        "book_ids": [str(b["book_id"]) for b in train_books],
                    },
                    "runs": [],
                }
            )

    successful = sum(1 for exp in experiments if exp.get("status") == "completed")
    failed = [exp for exp in experiments if exp.get("status") != "completed"]

    return {
        "evaluation_type": "leave_one_book_out",
        "processed_books_count": len(books),
        "successful_experiments_count": successful,
        "failed_experiments_count": len(failed),
        "vocab_sizes": list(vocab_sizes),
        "min_frequency": min_frequency,
        "aggregate_metrics": _aggregate_vocab_metrics(experiments, vocab_sizes),
        "experiments": experiments,
    }
