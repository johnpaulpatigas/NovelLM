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
    run_leave_one_book_out_evaluation,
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


def test_leave_one_book_out_evaluation_and_aggregates(tmp_path: Path) -> None:
    books = [
        _synthetic_book(
            "book-1",
            ["The lantern glowed in the rain.", "Mara opened the heavy oak door."] * 4,
        ),
        _synthetic_book(
            "book-2",
            ["Julian crossed the stone bridge.", "Wind swept through the valley."] * 4,
        ),
        _synthetic_book(
            "book-3",
            ["Elena studied the brass astrolabe.", "Stars shimmered above the tower."] * 4,
        ),
    ]

    summary = run_leave_one_book_out_evaluation(
        books=books,
        vocab_sizes=[265, 270],
        output_tokenizer_dir=tmp_path / "toks",
        min_frequency=2,
        overwrite=False,
    )

    assert summary["processed_books_count"] == 3
    assert summary["successful_experiments_count"] == 3
    assert summary["failed_experiments_count"] == 0
    assert summary["vocab_sizes"] == [265, 270]

    eval_ids = [exp["evaluation_book"]["book_id"] for exp in summary["experiments"]]
    assert eval_ids == ["book-1", "book-2", "book-3"]

    for idx, exp in enumerate(summary["experiments"]):
        held_out_id = exp["evaluation_book"]["book_id"]
        expected_train_ids = [b["book_id"] for j, b in enumerate(books) if j != idx]
        assert exp["training_books"]["book_ids"] == expected_train_ids
        assert held_out_id not in exp["training_books"]["book_ids"]
        assert len(exp["runs"]) == 2
        for run in exp["runs"]:
            assert run["serialization_verification"]["passed"] is True
            tok_path = Path(run["saved_tokenizer_path"])
            assert tok_path.exists()
            reloaded = load_tokenizer(tok_path)
            assert isinstance(reloaded, BPETokenizer)
            assert reloaded.corpus_provenance["held_out_book_id"] == held_out_id
            assert held_out_id not in reloaded.corpus_provenance["training_book_ids"]

    for vocab_size in (265, 270):
        agg = summary["aggregate_metrics"][str(vocab_size)]
        expected_bytes = sum(
            r["held_out_metrics"]["total_bytes"]
            for exp in summary["experiments"]
            for r in exp["runs"]
            if r["requested_vocab_size"] == vocab_size
        )
        expected_tokens = sum(
            r["held_out_metrics"]["total_tokens"]
            for exp in summary["experiments"]
            for r in exp["runs"]
            if r["requested_vocab_size"] == vocab_size
        )
        assert agg["total_held_out_bytes"] == expected_bytes
        assert agg["total_held_out_tokens"] == expected_tokens
        assert agg["byte_weighted_bytes_per_token"] == round(
            expected_bytes / expected_tokens, 4
        )
        assert agg["total_round_trip_failures"] == 0
        assert agg["serialization_failures"] == 0

    with pytest.raises(FileExistsError):
        run_leave_one_book_out_evaluation(
            books=books,
            vocab_sizes=[265],
            output_tokenizer_dir=tmp_path / "toks",
            min_frequency=2,
            overwrite=False,
        )


def test_leave_one_book_out_reports_failed_experiment() -> None:
    books = [
        _synthetic_book("book-ok-1", ["Narrative text one.", "More narrative text."] * 3),
        _synthetic_book("book-ok-2", ["Narrative text two.", "Another narrative line."] * 3),
        {
            "book_id": "book-empty",
            "source_sha256": "sha256-empty",
            "chapters": [
                {
                    "chapter_index": 0,
                    "content_role": "structural",
                    "paragraphs": [{"text": "Table of Contents"}],
                }
            ],
        },
    ]

    summary = run_leave_one_book_out_evaluation(
        books=books,
        vocab_sizes=[265],
        output_tokenizer_dir=None,
        min_frequency=2,
    )

    assert summary["processed_books_count"] == 3
    assert summary["successful_experiments_count"] == 2
    assert summary["failed_experiments_count"] == 1
    failed = [exp for exp in summary["experiments"] if exp["status"] == "failed"]
    assert len(failed) == 1
    assert failed[0]["evaluation_book"]["book_id"] == "book-empty"
    assert "No narrative paragraphs" in failed[0]["error"]


def test_cli_tokenizer_evaluate_heldout(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    import sys
    from novellm.__main__ import main
    from novellm.corpus.pipeline import SCHEMA_VERSION

    corpus_dir = tmp_path / "corpus"
    processed_dir = corpus_dir / "processed"
    processed_dir.mkdir(parents=True)

    books = [
        _synthetic_book("book-a", ["Alpha narrative sentence.", "Alpha second line."] * 4),
        _synthetic_book("book-b", ["Beta narrative sentence.", "Beta second line."] * 4),
    ]
    for book in books:
        book["schema_version"] = SCHEMA_VERSION
        book_path = processed_dir / f"{book['book_id']}.json"
        book_path.write_text(json.dumps(book), encoding="utf-8")

    report_dir = tmp_path / "reports"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "novellm",
            "tokenizer-evaluate-heldout",
            "--corpus-dir",
            str(corpus_dir),
            "--report-dir",
            str(report_dir),
            "--vocab-sizes",
            "265",
            "--min-frequency",
            "2",
        ],
    )
    main()
    captured = capsys.readouterr().out
    assert "Evaluating held-out book=book-a vocab_size=265" in captured
    assert "Evaluating held-out book=book-b vocab_size=265" in captured
    assert (report_dir / "leave-one-out-summary.json").exists()
    assert (report_dir / "experiment-book-a.json").exists()
    assert (report_dir / "experiment-book-b.json").exists()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "novellm",
            "tokenizer-evaluate-heldout",
            "--corpus-dir",
            str(corpus_dir),
            "--report-dir",
            str(report_dir),
            "--vocab-sizes",
            "265",
        ],
    )
    with pytest.raises(SystemExit):
        main()
