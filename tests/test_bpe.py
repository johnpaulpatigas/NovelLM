"""Tests for M2.3 byte-level BPE merge learning, serialization, and evaluation."""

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
