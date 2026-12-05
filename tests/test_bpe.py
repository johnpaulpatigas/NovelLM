"""Tests for M2.3 byte-level BPE merge learning, serialization, and evaluation."""

import hashlib
import json
from pathlib import Path

import pytest

from novellm.__main__ import main
from novellm.tokenizer import (
    BPEMerge,
    BPETokenizer,
    ByteTokenizer,
    TokenizerError,
    TokenizerFormatError,
    compare_tokenizers,
    load_tokenizer,
    save_tokenizer,
    tokenizer_from_dict,
    tokenizer_to_dict,
    train_bpe,
)
from novellm.tokenizer.bpe_trainer import (
    load_corpus_paragraphs,
    train_bpe_from_corpus,
)


def test_bpe_basic_training_and_overlapping_pairs() -> None:
    # "aaaa" has overlapping ("a", "a") pairs: non-overlapping left-to-right gives 2 merges of ("a", "a").
    tok, report = train_bpe(["aaaa", "abab"], target_vocab_size=262, min_frequency=2)
    assert tok.vocab_size == 262
    assert len(tok.merges) == 2
    assert tok.merges[0].result_id == 260
    assert tok.merges[1].result_id == 261
    assert tok.decode(tok.encode("aaaa")) == "aaaa"
    assert tok.decode(tok.encode("abab")) == "abab"
    assert report["actual_vocab_size"] == 262
    assert report["learned_merges"] == 2
    assert report["stopping_reason"] == "target_vocab_reached"


def test_bpe_deterministic_tie_breaking() -> None:
    # "ab" and "cd" both appear twice; lexicographically (97, 98) < (99, 100).
    tok1, _ = train_bpe(["ab", "cd", "ab", "cd"], target_vocab_size=261, min_frequency=2)
    tok2, _ = train_bpe(["ab", "cd", "ab", "cd"], target_vocab_size=261, min_frequency=2)
    assert tok1.merges == tok2.merges
    assert tok1.merges[0].merged_bytes == b"ab"


def test_bpe_early_stopping_on_min_frequency() -> None:
    tok, report = train_bpe(["xyz"], target_vocab_size=300, min_frequency=2)
    assert tok.vocab_size == 260
    assert len(tok.merges) == 0
    assert report["stopping_reason"] == "no_eligible_pairs"


def test_bpe_empty_and_single_byte_sequences() -> None:
    tok, report = train_bpe(["", "a", ""], target_vocab_size=270, min_frequency=1)
    assert tok.vocab_size == 260
    assert tok.encode("") == []
    assert tok.decode([]) == ""
    assert tok.encode("a") == [ord("a")]
    assert report["training_paragraphs"] == 3


def test_bpe_preserves_paragraph_boundaries() -> None:
    # 'a' at end of paragraph 1 and 'b' at start of paragraph 2 must never merge.
    tok, _ = train_bpe(["xa", "by", "xa", "by"], target_vocab_size=270, min_frequency=2)
    merged_bytes = {m.merged_bytes for m in tok.merges}
    assert b"ab" not in merged_bytes


def test_bpe_literary_round_trip_and_special_tokens() -> None:
    paragraphs = [
        '“I didn’t think you’d come,” Elena whispered.',
        '“Not yet,” Marcus said—glancing toward the rain-streaked window…',
        "Vaelen’s palimpsest lay open.",
    ] * 3
    tok, _ = train_bpe(paragraphs, target_vocab_size=280, min_frequency=2)
    unseen = "Seraphina Kestrel’s chiaroscuro—‘nevermore’… 100%!"
    encoded = tok.encode(unseen)
    assert tok.decode(encoded) == unseen
    assert tok.encode("<|bos|>") != tok.encode_special("<|bos|>")
    bos_id = tok.encode_special("<|bos|>")[0]
    assert tok.decode([bos_id] + encoded, include_special=False) == unseen
    assert tok.decode([bos_id] + encoded, include_special=True) == "<|bos|>" + unseen


def test_bpe_serialization_round_trip_and_validation(tmp_path: Path) -> None:
    tok, _ = train_bpe(["the quick brown fox " * 5], target_vocab_size=270, min_frequency=2)
    path = tmp_path / "bpe.json"
    save_tokenizer(tok, path)
    loaded = load_tokenizer(path)
    assert isinstance(loaded, BPETokenizer)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.merges == tok.merges
    assert loaded.encode("the quick brown fox") == tok.encode("the quick brown fox")

    # Tamper with integrity
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["vocab_size"] = 999
    with pytest.raises(TokenizerFormatError):
        tokenizer_from_dict(raw)


def test_m21_byte_tokenizer_still_loadable(tmp_path: Path) -> None:
    byte_tok = ByteTokenizer()
    path = tmp_path / "byte.json"
    save_tokenizer(byte_tok, path)
    loaded = load_tokenizer(path)
    assert isinstance(loaded, ByteTokenizer)
    assert loaded.vocab_size == 260


def test_bpe_rejects_invalid_merge_definitions() -> None:
    with pytest.raises(TokenizerError):
        BPETokenizer(
            merges=[
                BPEMerge(
                    rank=0,
                    left_id=256,  # special token cannot participate
                    right_id=97,
                    result_id=260,
                    merged_bytes=b"a",
                )
            ]
        )


def test_compare_tokenizers_and_cli(tmp_path: Path) -> None:
    paragraphs = ["“Hello, world!” she said." * 3, "Another paragraph with words." * 3]
    tok, _ = train_bpe(paragraphs, target_vocab_size=270, min_frequency=2)
    comparison = compare_tokenizers(paragraphs, [tok])
    assert len(comparison["results"]) == 2
    assert comparison["results"][0]["tokenizer_type"] == "byte"
    assert comparison["results"][1]["tokenizer_type"] == "bpe"
    assert comparison["results"][1]["compression_ratio_vs_byte"] >= 1.0
    assert comparison["results"][1]["round_trip_failures"] == 0


def _write_mixed_role_corpus(corpus_dir: Path) -> str:
    raw_dir = corpus_dir / "raw"
    processed_dir = corpus_dir / "processed"
    metadata_dir = corpus_dir / "metadata"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    raw_file = raw_dir / "book1.txt"
    raw_file.write_text("raw source text", encoding="utf-8")
    raw_sha256 = hashlib.sha256(raw_file.read_bytes()).hexdigest()

    book_payload = {
        "schema_version": 1,
        "book_id": "book-1",
        "metadata": {"title": "Mixed Role Novel"},
        "source": {
            "filename": "book1.txt",
            "sha256": raw_sha256,
        },
        "chapters": [
            {
                "chapter_id": "ch-1",
                "content_role": "structural",
                "paragraphs": [
                    {"text": "STRUCTURAL_ZZZZ TABLE OF CONTENTS ZZZZ"},
                ],
            },
            {
                "chapter_id": "ch-2",
                "content_role": "narrative",
                "paragraphs": [
                    {"text": "Narrative first paragraph."},
                    {"text": "Narrative second paragraph."},
                ],
            },
            {
                "chapter_id": "ch-3",
                "content_role": "supplementary",
                "paragraphs": [
                    {"text": "SUPPLEMENTARY_ZZZZ APPENDIX NOTES ZZZZ"},
                ],
            },
            {
                "chapter_id": "ch-4",
                "content_role": "unknown",
                "paragraphs": [
                    {"text": "UNKNOWN_ZZZZ FRONTMATTER ZZZZ"},
                ],
            },
            {
                "chapter_id": "ch-5",
                "paragraphs": [
                    {"text": "Legacy chapter paragraph."},
                ],
            },
        ],
    }
    (processed_dir / "book-1.json").write_text(
        json.dumps(book_payload), encoding="utf-8"
    )
    manifest_payload = {
        "schema_version": 1,
        "books": [
            {
                "book_id": "book-1",
                "processed_filename": "processed/book-1.json",
            }
        ],
    }
    (metadata_dir / "books.json").write_text(
        json.dumps(manifest_payload), encoding="utf-8"
    )
    return raw_sha256


def test_load_corpus_paragraphs_filters_to_narrative_and_legacy_only(tmp_path: Path) -> None:
    raw_sha256 = _write_mixed_role_corpus(tmp_path)

    paragraphs, provenance = load_corpus_paragraphs(corpus_dir=tmp_path)

    assert paragraphs == [
        "Narrative first paragraph.",
        "Narrative second paragraph.",
        "Legacy chapter paragraph.",
    ]
    assert provenance["source_books"] == 1
    assert provenance["source_book_ids"] == ["book-1"]
    assert provenance["source_sha256_hashes"] == {"book-1": raw_sha256}
    assert provenance["source_book_titles"] == {"book-1": "Mixed Role Novel"}
    assert provenance["content_role_filter"] == "narrative_only"
    assert provenance["included_narrative_chapters"] == 2
    assert provenance["excluded_chapters"] == 3
    assert provenance["excluded_chapters_by_role"] == {
        "structural": 1,
        "supplementary": 1,
        "unknown": 1,
    }
    assert provenance["used_paragraphs"] == 3


def test_load_corpus_paragraphs_preserves_source_hash_verification(tmp_path: Path) -> None:
    _write_mixed_role_corpus(tmp_path)
    (tmp_path / "raw" / "book1.txt").write_text("tampered", encoding="utf-8")

    with pytest.raises(TokenizerError, match="Source SHA-256 mismatch"):
        load_corpus_paragraphs(corpus_dir=tmp_path)


def test_train_bpe_from_corpus_uses_filtered_narrative_paragraphs(tmp_path: Path) -> None:
    _write_mixed_role_corpus(tmp_path)

    tokenizer, report = train_bpe_from_corpus(
        corpus_dir=tmp_path,
        target_vocab_size=262,
        min_frequency=2,
    )

    assert report["training_paragraphs"] == 3
    assert report["used_paragraphs"] == 3
    assert report["included_narrative_chapters"] == 2
    assert report["excluded_chapters"] == 3
    assert report["excluded_chapters_by_role"] == {
        "structural": 1,
        "supplementary": 1,
        "unknown": 1,
    }
    # "ZZ" appears 6 times in excluded chapters but 0 times in narrative/legacy chapters.
    assert tokenizer.encode("ZZ") == [ord("Z"), ord("Z")]
