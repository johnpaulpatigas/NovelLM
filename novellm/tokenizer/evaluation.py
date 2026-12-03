"""Evaluation and comparison utilities for byte-level and BPE tokenizers."""

from collections import Counter
from typing import Any, Dict, Iterable, List, Sequence, Tuple, Union

from novellm.tokenizer.base import ByteTokenizer
from novellm.tokenizer.bpe import BPETokenizer


LITERARY_EDGE_CASE_FIXTURES: Tuple[Tuple[str, str], ...] = (
    ("dialogue", '“I didn’t think you’d come,” Elena whispered.'),
    ("dialogue_attribution", '“Not yet,” Marcus said, glancing toward the rain-streaked window.'),
    ("descriptive_prose", "Amber light spilled across the cobblestones, softening the sharp edges of the alley."),
    ("contractions", "We've shouldn't wouldn't they're I'd you'll it's."),
    ("possessives", "Elena's notebook, the travellers' lanterns, Charles's coat."),
    ("chapter_heading", "Chapter XII: The Observatory at Midnight"),
    ("scene_break", "* * *"),
    ("punctuation_heavy", "Wait—what? No... impossible! (Or was it?)"),
    ("fictional_names", "Vaelen, Seraphina Kestrel, and Lord Oakhaven"),
    ("uncommon_vocab", "chiaroscuro, crepuscular, palimpsest, susurrus"),
)


def evaluate_tokenizer_on_paragraphs(
    tokenizer: Union[ByteTokenizer, BPETokenizer],
    paragraphs: Sequence[str],
    baseline_total_tokens: int,
) -> Dict[str, Any]:
    """Evaluate a tokenizer on paragraph sequences and compute compression metrics."""
    token_counts: Counter = Counter()
    total_tokens = 0
    total_bytes = 0
    round_trip_failures = 0

    for paragraph in paragraphs:
        encoded = tokenizer.encode(paragraph)
        decoded = tokenizer.decode(encoded)
        if decoded != paragraph:
            round_trip_failures += 1
        total_tokens += len(encoded)
        total_bytes += len(paragraph.encode("utf-8"))
        token_counts.update(encoded)

    paragraph_count = len(paragraphs)
    avg_tokens_per_paragraph = (
        round(total_tokens / paragraph_count, 4) if paragraph_count else 0.0
    )
    avg_bytes_per_token = round(total_bytes / total_tokens, 4) if total_tokens else 0.0
    compression_ratio = (
        round(baseline_total_tokens / total_tokens, 4) if total_tokens else 0.0
    )
    used_vocab_count = len(token_counts)
    vocab_utilization_pct = (
        round(100.0 * used_vocab_count / tokenizer.vocab_size, 2)
        if tokenizer.vocab_size
        else 0.0
    )

    longest_token_bytes = 1
    for token in tokenizer.id_to_token.values():
        if isinstance(token, bytes) and len(token) > longest_token_bytes:
            longest_token_bytes = len(token)

    common_tokens = []
    for token_id, freq in token_counts.most_common(15):
        tok = tokenizer.id_to_token[token_id]
        if isinstance(tok, bytes):
            preview = tok.decode("utf-8", errors="replace")
            hex_val = tok.hex()
        else:
            preview = str(tok)
            hex_val = ""
        common_tokens.append(
            {
                "token_id": token_id,
                "frequency": freq,
                "bytes_hex": hex_val,
                "text_preview": preview,
            }
        )

    edge_cases: Dict[str, Any] = {}
    for label, sample in LITERARY_EDGE_CASE_FIXTURES:
        enc = tokenizer.encode(sample)
        dec = tokenizer.decode(enc)
        edge_cases[label] = {
            "byte_length": len(sample.encode("utf-8")),
            "token_length": len(enc),
            "round_trip_exact": dec == sample,
        }

    return {
        "tokenizer_type": tokenizer.tokenizer_type,
        "vocab_size": tokenizer.vocab_size,
        "learned_merges": len(tokenizer.merges) if isinstance(tokenizer, BPETokenizer) else 0,
        "total_tokens": total_tokens,
        "total_bytes": total_bytes,
        "paragraphs": paragraph_count,
        "avg_tokens_per_paragraph": avg_tokens_per_paragraph,
        "avg_bytes_per_token": avg_bytes_per_token,
        "compression_ratio_vs_byte": compression_ratio,
        "used_vocabulary_entries": used_vocab_count,
        "vocabulary_utilization_pct": vocab_utilization_pct,
        "longest_token_byte_length": longest_token_bytes,
        "round_trip_failures": round_trip_failures,
        "common_tokens": common_tokens,
        "literary_edge_cases": edge_cases,
    }


def compare_tokenizers(
    paragraphs: Sequence[str],
    bpe_tokenizers: Iterable[BPETokenizer],
) -> Dict[str, Any]:
    """Compare byte-level baseline against one or more trained BPE tokenizers."""
    baseline = ByteTokenizer()
    baseline_total_tokens = sum(len(p.encode("utf-8")) for p in paragraphs)
    results: List[Dict[str, Any]] = [
        evaluate_tokenizer_on_paragraphs(baseline, paragraphs, baseline_total_tokens)
    ]
    for tok in bpe_tokenizers:
        results.append(
            evaluate_tokenizer_on_paragraphs(tok, paragraphs, baseline_total_tokens)
        )
    return {
        "paragraphs": len(paragraphs),
        "baseline_total_bytes": baseline_total_tokens,
        "results": results,
    }
