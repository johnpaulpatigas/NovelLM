"""Tests for M2.4 held-out literary tokenizer evaluation and benchmarking."""

from pathlib import Path
import pytest

from novellm.tokenizer.base import ByteTokenizer
from novellm.tokenizer.benchmark import (
    benchmark_tokenizer_on_text,
    generate_synthetic_text,
    run_long_input_benchmarks,
)
from novellm.tokenizer.bpe import BPETokenizer
from novellm.tokenizer.bpe_trainer import train_bpe
from novellm.tokenizer.heldout import (
    EXPANDED_LITERARY_FIXTURES,
    compute_generalization_metrics,
    evaluate_literary_fixtures,
    evaluate_tokenizer_detailed,
    extract_book_paragraphs,
    extract_book_paragraphs_with_stats,
    run_heldout_experiment,
    verify_serialization_consistency,
)
from novellm.tokenizer.serialization import load_tokenizer, save_tokenizer


def _synthetic_book(book_id: str, paragraphs: list[str]) -> dict:
    return {
        "book_id": book_id,
        "source_sha256": f"sha256-{book_id}",
        "chapters": [
            {
                "chapter_index": 0,
                "title": "Chapter 1",
                "paragraphs": [{"text": p} for p in paragraphs],
            }
        ],
    }


def test_book_level_separation_and_two_way_experiments(tmp_path: Path) -> None:
    book_a = _synthetic_book(
        "book-a",
        [
            "“We must leave before dawn,” Elena said.",
            "The lanterns flickered along the wet cobblestones.",
            "Elena checked her notebook twice.",
        ]
        * 5,
    )
    book_b = _synthetic_book(
        "book-b",
        [
            "“Wait—what was that?” Marcus whispered.",
            "Shadows stretched across the observatory floor.",
            "Zephaniah's astrolabe gleamed in the moonlight.",
        ]
        * 5,
    )

    exp_a = run_heldout_experiment(
        "experiment-a",
        book_a,
        book_b,
        vocab_sizes=[270],
        output_tokenizer_dir=tmp_path / "tok_a",
        min_frequency=2,
    )
    exp_b = run_heldout_experiment(
        "experiment-b",
        book_b,
        book_a,
        vocab_sizes=[270],
        output_tokenizer_dir=tmp_path / "tok_b",
        min_frequency=2,
    )

    assert exp_a["training_book"]["book_id"] == "book-a"
    assert exp_a["evaluation_book"]["book_id"] == "book-b"
    assert exp_b["training_book"]["book_id"] == "book-b"
    assert exp_b["evaluation_book"]["book_id"] == "book-a"

    run_a = exp_a["runs"][0]
    run_b = exp_b["runs"][0]
    assert run_a["held_out_metrics"]["round_trip_failures"] == 0
    assert run_b["held_out_metrics"]["round_trip_failures"] == 0
    assert run_a["serialization_verification"]["passed"] is True
    assert run_b["serialization_verification"]["passed"] is True


def test_metrics_and_empty_text_handling() -> None:
    tok = ByteTokenizer()
    empty_metrics = evaluate_tokenizer_detailed(tok, [])
    assert empty_metrics["paragraphs"] == 0
    assert empty_metrics["total_bytes"] == 0
    assert empty_metrics["total_tokens"] == 0
    assert empty_metrics["compression_ratio_vs_byte"] == 0.0
    assert empty_metrics["round_trip_failures"] == 0

    gen = compute_generalization_metrics(
        {
            "compression_ratio_vs_byte": 2.5,
            "learned_vocab_utilization_pct": 90.0,
            "pct_bytes_in_multi_byte_tokens": 80.0,
        },
        {
            "compression_ratio_vs_byte": 2.0,
            "learned_vocab_utilization_pct": 75.0,
            "pct_bytes_in_multi_byte_tokens": 65.0,
        },
    )
    assert gen["compression_difference"] == 0.5
    assert gen["relative_compression_degradation_pct"] == 20.0


def test_literary_fixtures_exact_round_trip() -> None:
    paragraphs = [text for _, text in EXPANDED_LITERARY_FIXTURES]
    bpe, _ = train_bpe(paragraphs * 3, target_vocab_size=290, min_frequency=2)
    results = evaluate_literary_fixtures(
        [("byte", ByteTokenizer()), ("bpe-290", bpe)]
    )
    assert len(results) == len(EXPANDED_LITERARY_FIXTURES)
    for label, entry in results.items():
        assert entry["tokenizers"]["byte"]["round_trip_exact"] is True
        assert entry["tokenizers"]["bpe-290"]["round_trip_exact"] is True


def test_serialization_consistency_and_byte_backward_compat(tmp_path: Path) -> None:
    bpe, _ = train_bpe(
        ["The quick brown fox.", "The quick brown dog."] * 3,
        target_vocab_size=268,
        min_frequency=2,
        corpus_provenance={"book_id": "synthetic"},
    )
    check = verify_serialization_consistency(
        bpe, ["The quick brown fox.", "Unseen words: xylophone!"], work_dir=tmp_path
    )
    assert check["passed"] is True
    assert check["sha256_integrity_verified"] is True

    byte_tok = ByteTokenizer()
    byte_path = tmp_path / "byte.json"
    save_tokenizer(byte_tok, byte_path)
    reloaded_byte = load_tokenizer(byte_path)
    assert isinstance(reloaded_byte, ByteTokenizer)
    assert reloaded_byte.encode("Hello!") == byte_tok.encode("Hello!")


def test_long_input_benchmark_reproducible_and_exact() -> None:
    text_a = generate_synthetic_text(2048)
    text_b = generate_synthetic_text(2048)
    assert text_a == text_b
    assert len(text_a.encode("utf-8")) >= 2048

    bpe, _ = train_bpe([text_a], target_vocab_size=275, min_frequency=2)
    bench = run_long_input_benchmarks(
        [("byte", ByteTokenizer()), ("bpe-275", bpe)],
        workloads=[("small", 256), ("medium", 2048)],
        track_memory=False,
    )
    assert bench["workloads"]["small"]["tokenizers"]["bpe-275"]["round_trip_exact"] is True
    assert bench["workloads"]["medium"]["tokenizers"]["bpe-275"]["round_trip_exact"] is True


def test_extract_book_paragraphs_narrative_only_and_legacy_roles() -> None:
    book = {
        "book_id": "book-roles",
        "chapters": [
            {
                "chapter_index": 0,
                "content_role": "structural",
                "paragraphs": [{"text": "Table of Contents"}],
            },
            {
                "chapter_index": 1,
                "content_role": "narrative",
                "paragraphs": [{"text": "First narrative paragraph."}, {"text": "Second narrative paragraph."}],
            },
            {
                "chapter_index": 2,
                "content_role": "supplementary",
                "paragraphs": [{"text": "Author's Note"}],
            },
            {
                "chapter_index": 3,
                # Legacy chapter without content_role -> treated as narrative
                "paragraphs": ["Legacy string paragraph.", {"text": "Legacy dict paragraph."}],
            },
            {
                "chapter_index": 4,
                "content_role": "unknown",
                "paragraphs": [{"text": "Unknown section"}],
            },
            {
                "chapter_index": 5,
                "content_role": "narrative",
                "paragraphs": [{"text": "Final narrative paragraph."}],
            },
        ],
    }

    paragraphs, included_chapters, para_count = extract_book_paragraphs(book)
    assert paragraphs == [
        "First narrative paragraph.",
        "Second narrative paragraph.",
        "Legacy string paragraph.",
        "Legacy dict paragraph.",
        "Final narrative paragraph.",
    ]
    assert included_chapters == 3
    assert para_count == 5

    stats = extract_book_paragraphs_with_stats(book)
    assert stats.total_chapters == 6
    assert stats.included_chapters == 3
    assert stats.excluded_chapters == 3
    assert stats.excluded_chapters_by_role == {
        "structural": 1,
        "supplementary": 1,
        "unknown": 1,
    }
    assert stats.paragraph_count == 5
