"""Long-input performance benchmarking for NovelLM tokenizers."""

import time
import tracemalloc
from typing import Any, Dict, List, Sequence, Tuple, Union

from novellm.tokenizer.base import ByteTokenizer
from novellm.tokenizer.bpe import BPETokenizer


_SYNTHETIC_PARAGRAPHS: Tuple[str, ...] = (
    '“You’re late,” Mara said, glancing toward the rain-streaked window.',
    "Amber light spilled across the cobblestones, softening the sharp edges of the narrow alley.",
    '“The bridge was out,” Julian replied. “We had to cross at the old mill.”',
    "Elena's notebook lay open beside the lantern, its margins filled with hasty notes.",
    "Wait—what? No... impossible! He hesitated, then stepped forward into the dark.",
    "Chapter XII: The Observatory at Midnight",
)


def generate_synthetic_text(target_bytes: int) -> str:
    """Deterministically generate English literary-style text of at least target_bytes."""
    if target_bytes <= 0:
        return ""
    chunks: List[str] = []
    current_bytes = 0
    idx = 0
    sep = "\n\n"
    sep_bytes = len(sep.encode("utf-8"))
    while current_bytes < target_bytes:
        para = _SYNTHETIC_PARAGRAPHS[idx % len(_SYNTHETIC_PARAGRAPHS)]
        if chunks:
            chunks.append(sep)
            current_bytes += sep_bytes
        chunks.append(para)
        current_bytes += len(para.encode("utf-8"))
        idx += 1
    return "".join(chunks)


DEFAULT_BENCHMARK_WORKLOADS: Tuple[Tuple[str, int], ...] = (
    ("short_paragraph", 64),
    ("typical_paragraph", 400),
    ("long_paragraph", 2_048),
    ("chapter_sized", 20_480),
    ("multi_chapter", 204_800),
    ("multi_megabyte", 2_000_000),
)


def benchmark_tokenizer_on_text(
    tokenizer: Union[ByteTokenizer, BPETokenizer],
    text: str,
    track_memory: bool = True,
) -> Dict[str, Any]:
    """Benchmark encode/decode speed, throughput, peak memory, and exactness."""
    input_bytes = len(text.encode("utf-8"))

    if track_memory:
        tracemalloc.start()

    t0 = time.perf_counter()
    encoded = tokenizer.encode(text)
    t1 = time.perf_counter()
    decoded = tokenizer.decode(encoded)
    t2 = time.perf_counter()

    peak_memory_bytes = 0
    if track_memory:
        _, peak_memory_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    encode_seconds = t1 - t0
    decode_seconds = t2 - t1
    mb = input_bytes / (1024 * 1024)
    encode_mb_per_sec = round(mb / encode_seconds, 4) if encode_seconds > 0 else 0.0
    decode_mb_per_sec = round(mb / decode_seconds, 4) if decode_seconds > 0 else 0.0

    return {
        "input_bytes": input_bytes,
        "token_count": len(encoded),
        "encode_seconds": round(encode_seconds, 6),
        "decode_seconds": round(decode_seconds, 6),
        "encode_mb_per_sec": encode_mb_per_sec,
        "decode_mb_per_sec": decode_mb_per_sec,
        "peak_memory_bytes": peak_memory_bytes,
        "round_trip_exact": decoded == text,
    }


def run_long_input_benchmarks(
    tokenizers: Sequence[Tuple[str, Union[ByteTokenizer, BPETokenizer]]],
    workloads: Sequence[Tuple[str, int]] = DEFAULT_BENCHMARK_WORKLOADS,
    track_memory: bool = True,
) -> Dict[str, Any]:
    """Run long-input benchmarks across multiple workloads and tokenizers."""
    results: Dict[str, Any] = {}
    for workload_name, target_bytes in workloads:
        text = generate_synthetic_text(target_bytes)
        actual_bytes = len(text.encode("utf-8"))
        tok_results: Dict[str, Any] = {}
        for tok_name, tok in tokenizers:
            tok_results[tok_name] = benchmark_tokenizer_on_text(
                tok, text, track_memory=track_memory
            )
        results[workload_name] = {
            "target_bytes": target_bytes,
            "actual_bytes": actual_bytes,
            "tokenizers": tok_results,
        }
    return {
        "workloads": results,
    }
