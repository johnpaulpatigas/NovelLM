#!/usr/bin/env python3
"""Read-only checkpoint next-token and greedy-generation diagnostic (stdout report)."""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from novellm.generation import (  # noqa: E402
    GenerationConfig,
    apply_generation_sampling_masks,
    decode_generated_tokens,
    generate_text,
    load_model_for_generation,
)
from novellm.tokenizer import load_tokenizer  # noqa: E402
from novellm.tokenizer.base import TokenizerError  # noqa: E402
from novellm.tokenizer.special_tokens import (  # noqa: E402
    BOS_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    SEP_TOKEN,
)


def _special_id(tokenizer: Any, name: str) -> Optional[int]:
    try:
        if hasattr(tokenizer, "special_token_id"):
            return int(tokenizer.special_token_id(name))
        return int(tokenizer.special_tokens.id_for_token(name))
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def _token_piece(tokenizer: Any, token_id: int) -> str:
    id_to_token = tokenizer.id_to_token
    if token_id not in id_to_token:
        return "<unknown>"
    token = id_to_token[token_id]
    if isinstance(token, bytes):
        try:
            return token.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            return repr(token)
    return str(token)


def _token_label(tokenizer: Any, token_id: int) -> str:
    piece = _token_piece(tokenizer, token_id)
    id_to_token = tokenizer.id_to_token.get(token_id)
    if isinstance(id_to_token, str):
        return "{!r} (special)".format(piece)
    if isinstance(id_to_token, bytes):
        return "{!r} (bytes {!r})".format(piece, id_to_token)
    return repr(piece)


def _single_token_decode(tokenizer: Any, token_id: int) -> str:
    try:
        return decode_generated_tokens(tokenizer, [token_id])
    except TokenizerError as exc:
        return "<decode error: {}>".format(exc)


def _format_prob(probability: float) -> str:
    if probability == 0.0:
        return "0"
    if probability < 1e-6:
        return "{:.3e}".format(probability)
    return "{:.6f}".format(probability)


def _longest_repeated_run(token_ids: Sequence[int]) -> Tuple[int, int, Optional[int]]:
    if not token_ids:
        return 0, 0, None
    best_len = 1
    best_start = 0
    best_id = token_ids[0]
    current_len = 1
    for index in range(1, len(token_ids)):
        if token_ids[index] == token_ids[index - 1]:
            current_len += 1
        else:
            if current_len > best_len:
                best_len = current_len
                best_start = index - current_len
                best_id = token_ids[index - 1]
            current_len = 1
    if current_len > best_len:
        best_len = current_len
        best_start = len(token_ids) - current_len
        best_id = token_ids[-1]
    return best_start, best_len, best_id


def _repeated_bigram_rate(token_ids: Sequence[int]) -> float:
    if len(token_ids) < 2:
        return 0.0
    bigrams = [(token_ids[i], token_ids[i + 1]) for i in range(len(token_ids) - 1)]
    counts = Counter(bigrams)
    return float(sum(count for count in counts.values() if count > 1)) / float(len(bigrams))


def _malformed_byte_segments(tokenizer: Any, token_ids: Sequence[int]) -> List[str]:
    issues: List[str] = []
    byte_ids = [
        token_id
        for token_id in token_ids
        if isinstance(tokenizer.id_to_token.get(token_id), bytes)
    ]
    buffer: List[int] = []
    for token_id in token_ids:
        token = tokenizer.id_to_token.get(token_id)
        if isinstance(token, bytes):
            buffer.append(token_id)
            continue
        if buffer:
            try:
                tokenizer.decode(tuple(buffer))
            except TokenizerError as exc:
                issues.append(
                    "bytes {}: {}".format(
                        [tokenizer.id_to_token[i] for i in buffer], exc
                    )
                )
            buffer = []
    if buffer:
        try:
            tokenizer.decode(tuple(buffer))
        except TokenizerError as exc:
            issues.append(
                "tail bytes {}: {}".format(
                    [tokenizer.id_to_token[i] for i in buffer], exc
                )
            )
    if byte_ids:
        try:
            tokenizer.decode(tuple(byte_ids))
        except TokenizerError as exc:
            issues.append("full byte stream: {}".format(exc))
    return issues


def _word_like_score(text: str) -> float:
    words = re.findall(r"[A-Za-z']+", text)
    if not text.strip():
        return 0.0
    return float(len(words)) / max(len(text.split()), 1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "../NovelLM-Corpus/checkpoints/m3.6-fourteen-book-chapter-v1/best.pt"
        ),
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("../NovelLM-Corpus/tokenizers/bpe-4096-fourteen-book-literary.json"),
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--prompt",
        default=(
            "Mara found the letter beneath the floorboards on the morning she decided "
            "to leave. The paper was yellowed, the ink almost faded, but the first "
            "sentence was clear: You must never return to the house by the sea."
        ),
    )
    parser.add_argument("--greedy-steps", type=int, default=50)
    args = parser.parse_args()

    checkpoint_path = args.checkpoint.resolve()
    tokenizer_path = args.tokenizer.resolve()
    if not checkpoint_path.is_file():
        print("Checkpoint not found: {}".format(checkpoint_path), file=sys.stderr)
        return 1
    if not tokenizer_path.is_file():
        print("Tokenizer not found: {}".format(tokenizer_path), file=sys.stderr)
        return 1

    prompt: str = args.prompt
    tokenizer = load_tokenizer(tokenizer_path)
    model, payload = load_model_for_generation(
        checkpoint_path,
        tokenizer=tokenizer,
        tokenizer_path=tokenizer_path,
        device=args.device,
    )
    model.eval()
    model_device = next(model.parameters()).device

    print("=" * 72)
    print("NovelLM checkpoint prediction diagnostic")
    print("=" * 72)
    print("Checkpoint: {}".format(checkpoint_path))
    print("Tokenizer:  {}".format(tokenizer_path))
    print("Device:     {}".format(args.device))
    print("Vocab size: {} (model config {})".format(
        tokenizer.vocab_size, model.config.vocab_size
    ))
    print("max_seq_len: {}".format(model.config.max_seq_len))
    progress = payload.get("progress", {})
    if isinstance(progress, dict):
        print(
            "Checkpoint progress: epoch={} updates={} best_val={}".format(
                progress.get("epoch"),
                progress.get("optimizer_updates"),
                progress.get("best_validation_loss", progress.get("validation_loss")),
            )
        )
    print()

    # --- 1. Prompt encoding ---
    print("--- 1. Prompt encoding ---")
    prompt_ids = list(tokenizer.encode(prompt))
    round_trip = tokenizer.decode(prompt_ids)
    matches = round_trip == prompt
    print("Token count: {}".format(len(prompt_ids)))
    print("Round-trip matches original: {}".format(matches))
    if not matches:
        print("Original length (chars): {}".format(len(prompt)))
        print("Round-trip length (chars): {}".format(len(round_trip)))
        for index, (left, right) in enumerate(zip(prompt, round_trip)):
            if left != right:
                print("First mismatch at char index {}: {!r} vs {!r}".format(index, left, right))
                break
        if len(prompt) != len(round_trip):
            print("Length delta: {}".format(len(round_trip) - len(prompt)))
    print("First 24 token IDs: {}".format(prompt_ids[:24]))
    print()

    max_seq_len = model.config.max_seq_len
    context_ids = prompt_ids[-max_seq_len:] if len(prompt_ids) > max_seq_len else list(prompt_ids)
    if len(prompt_ids) > max_seq_len:
        print(
            "Prompt truncated for model context: {} -> {} tokens".format(
                len(prompt_ids), len(context_ids)
            )
        )
        print()

    # --- 2. First forward pass / top-20 ---
    print("--- 2. Next-token distribution (after full prompt context) ---")
    with torch.no_grad():
        input_tensor = torch.tensor([context_ids], dtype=torch.long, device=model_device)
        logits = model(input_tensor)
        next_logits = logits[0, -1, :].clone()
        full_logits = next_logits.detach().cpu().float()
        masked_logits = next_logits.clone()
        apply_generation_sampling_masks(masked_logits, model, tokenizer)

    finite_mask = torch.isfinite(full_logits)
    finite_count = int(finite_mask.sum().item())
    print("Logits finite: {} / {}".format(finite_count, full_logits.numel()))
    if finite_count:
        finite_values = full_logits[finite_mask]
        print(
            "Logits stats (all positions): min={:.4f} max={:.4f} std={:.4f}".format(
                float(finite_values.min().item()),
                float(finite_values.max().item()),
                float(finite_values.std().item()),
            )
        )
        neg_inf_count = int((~finite_mask).sum().item())
        if neg_inf_count:
            print("Non-finite logit count: {}".format(neg_inf_count))
    else:
        print("ERROR: no finite logits")
        return 2

    probs = F.softmax(masked_logits.cpu().float(), dim=-1)
    top_probs, top_ids = torch.topk(probs, k=min(20, probs.numel()))
    greedy_id = int(torch.argmax(masked_logits.cpu()).item())
    print("Greedy argmax (after PAD/BOS mask): id={} piece={}".format(
        greedy_id, _token_label(tokenizer, greedy_id)
    ))
    print()
    print("{:>6}  {:>6}  {:>10}  {}".format("rank", "id", "prob", "token"))
    print("-" * 72)
    for rank, (token_id, probability) in enumerate(
        zip(top_ids.tolist(), top_probs.tolist()), start=1
    ):
        token_id = int(token_id)
        print(
            "{:>6}  {:>6}  {:>10}  {}".format(
                rank,
                token_id,
                _format_prob(float(probability)),
                _token_label(tokenizer, token_id),
            )
        )
    print()

    # --- 3. Greedy rollout with per-step capture ---
    print("--- 3. Greedy generation ({} steps) ---".format(args.greedy_steps))
    generated_ids: List[int] = []
    rollout_context = list(context_ids)
    with torch.no_grad():
        for step in range(args.greedy_steps):
            window = rollout_context[-max_seq_len:]
            input_tensor = torch.tensor([window], dtype=torch.long, device=model_device)
            logits = model(input_tensor)
            step_logits = logits[0, -1, :].clone()
            apply_generation_sampling_masks(step_logits, model, tokenizer)
            if not torch.isfinite(step_logits).any():
                print("Step {}: no finite logits; stopping".format(step + 1))
                break
            next_id = int(torch.argmax(step_logits.cpu()).item())
            generated_ids.append(next_id)
            rollout_context.append(next_id)
            eos_id = _special_id(tokenizer, EOS_TOKEN)
            if eos_id is not None and next_id == eos_id:
                print("EOS at step {}; stopping early".format(step + 1))
                break

    print("{:>4}  {:>6}  {:>12}  {:>14}  {}".format(
        "step", "id", "piece", "step_decode", "cumulative_decode"
    ))
    print("-" * 96)
    cumulative: List[int] = []
    for step, token_id in enumerate(generated_ids, start=1):
        cumulative.append(token_id)
        step_text = _single_token_decode(tokenizer, token_id)
        cum_text = decode_generated_tokens(tokenizer, cumulative)
        print(
            "{:>4}  {:>6}  {:>12}  {:>14}  {!r}".format(
                step,
                token_id,
                _token_piece(tokenizer, token_id)[:12],
                step_text[:14],
                cum_text[:80] + ("…" if len(cum_text) > 80 else ""),
            )
        )
    print()
    full_generated = decode_generated_tokens(tokenizer, generated_ids)
    print("Full generated text ({}):".format(len(generated_ids)))
    print(full_generated)
    print()

    # --- 4. Patterns / specials / bytes ---
    print("--- 4. Token pattern analysis ---")
    specials = {
        PAD_TOKEN: _special_id(tokenizer, PAD_TOKEN),
        BOS_TOKEN: _special_id(tokenizer, BOS_TOKEN),
        EOS_TOKEN: _special_id(tokenizer, EOS_TOKEN),
        SEP_TOKEN: _special_id(tokenizer, SEP_TOKEN),
    }
    special_hits = {
        name: [index + 1 for index, token_id in enumerate(generated_ids) if token_id == sid]
        for name, sid in specials.items()
        if sid is not None
    }
    print("Special-token step indices: {}".format(special_hits))
    run_start, run_len, run_id = _longest_repeated_run(generated_ids)
    print(
        "Longest consecutive identical token: length={} id={} piece={} starting step {}".format(
            run_len,
            run_id,
            _token_label(tokenizer, run_id) if run_id is not None else None,
            run_start + 1,
        )
    )
    print("Repeated bigram rate: {:.3f}".format(_repeated_bigram_rate(generated_ids)))
    dup_counts = Counter(generated_ids)
    top_repeats = dup_counts.most_common(8)
    print("Most frequent token IDs:")
    for token_id, count in top_repeats:
        print("  id={} count={} piece={}".format(token_id, count, _token_label(tokenizer, token_id)))
    malformed = _malformed_byte_segments(tokenizer, generated_ids)
    print("Malformed UTF-8 byte segments in generated IDs: {}".format(
        len(malformed) if malformed else 0
    ))
    for issue in malformed[:10]:
        print("  {}".format(issue))
    print()

    # --- 5. When incoherence emerges (operational metrics, not subjective) ---
    print("--- 5. Continuation coherence indicators ---")
    first_step_text = _single_token_decode(tokenizer, generated_ids[0]) if generated_ids else ""
    first_greedy_from_top = _single_token_decode(tokenizer, greedy_id)
    print(
        "First greedy step decode: {!r} (matches top-1 forward pass: {})".format(
            first_step_text, first_step_text == first_greedy_from_top
        )
    )
    prefix_scores: List[Tuple[int, float, str]] = []
    for length in range(1, min(len(generated_ids), 20) + 1):
        prefix = generated_ids[:length]
        text = decode_generated_tokens(tokenizer, prefix)
        prefix_scores.append((length, _word_like_score(text), text))
    print("Word-like score by prefix length (regex words / whitespace chunks):")
    for length, score, text in prefix_scores:
        flag = ""
        if length == 1:
            flag = " <- first token"
        print("  n={:>2} score={:.3f} text={!r}{}".format(length, score, text[:60], flag))
    print()

    # --- 6. Library generate_text cross-check ---
    print("--- 6. generate_text() cross-check (greedy, stop_on_eos=True) ---")
    result = generate_text(
        model,
        tokenizer,
        prompt,
        GenerationConfig(
            max_new_tokens=args.greedy_steps,
            greedy=True,
            stop_on_eos=True,
        ),
    )
    print("generated_token_count: {}".format(result.generated_token_count))
    print("stopped_on_eos: {}".format(result.stopped_on_eos))
    print("generated_text matches manual rollout: {}".format(
        result.generated_text == full_generated
        and result.generated_token_count == len(generated_ids)
    ))
    print()
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())