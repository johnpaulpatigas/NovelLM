"""Autoregressive text generation for NovelLM."""

from __future__ import annotations

import codecs
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

LayerKeyValue = Tuple[torch.Tensor, torch.Tensor]

from novellm.generation.config import GenerationConfig
from novellm.generation.sampling import (
    apply_no_repeat_ngram,
    apply_repetition_penalty,
    make_generator,
    sample_next_token,
)
from novellm.model import NovelLM, TransformerConfig
from novellm.tokenizer.base import TokenizerError
from novellm.tokenizer.special_tokens import BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, SEP_TOKEN
from novellm.training.checkpoint import (
    read_transformer_checkpoint,
    tokenizer_identity_from_artifact,
    validate_generation_tokenizer_identity,
)
from scripts.environment import select_device

GENERATED_PARAGRAPH_BREAK = "\n\n"


@dataclass(frozen=True)
class GenerationResult:
    """Result of an autoregressive text generation run."""

    prompt: str
    generated_text: str
    text: str
    prompt_token_count: int
    generated_token_count: int
    prompt_truncated: bool
    stopped_on_eos: bool
    device: str


def _special_token_id(tokenizer: Any, token_str: str) -> Optional[int]:
    special_tokens = getattr(tokenizer, "special_tokens", None)
    if special_tokens is None:
        return None
    if hasattr(special_tokens, "id_for_token"):
        try:
            return int(special_tokens.id_for_token(token_str))
        except (KeyError, ValueError):
            return None
    if hasattr(special_tokens, "token_to_id"):
        try:
            return int(special_tokens.token_to_id(token_str))
        except KeyError:
            return None
    return None


def _validate_model_and_tokenizer(model: NovelLM, tokenizer: Any) -> None:
    if not isinstance(model, NovelLM):
        raise TypeError("model must be a NovelLM instance.")
    vocab_size = getattr(tokenizer, "vocab_size", None)
    if not isinstance(vocab_size, int) or isinstance(vocab_size, bool):
        raise TypeError("tokenizer must expose an integer vocab_size attribute.")
    if vocab_size != model.config.vocab_size:
        raise ValueError(
            "Tokenizer vocab_size ({}) does not match model vocab_size ({}).".format(
                vocab_size, model.config.vocab_size
            )
        )


def _trailing_byte_prefix(tokenizer: Any, token_ids: Sequence[int]) -> bytes:
    """Return trailing byte-merge payload still buffered at end of ``token_ids``."""
    id_to_token = getattr(tokenizer, "id_to_token", None)
    if id_to_token is None:
        return b""
    chunks: List[bytes] = []
    for token_id in reversed(token_ids):
        if token_id not in id_to_token:
            break
        token = id_to_token[token_id]
        if not isinstance(token, bytes):
            break
        chunks.append(token)
    if not chunks:
        return b""
    return b"".join(reversed(chunks))


def _utf8_continuation_ok(prefix: bytes, piece: bytes) -> bool:
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    try:
        decoder.decode(prefix + piece, final=False)
        return True
    except UnicodeDecodeError:
        return False


def apply_utf8_byte_continuation_mask(
    next_logits: torch.Tensor,
    tokenizer: Any,
    token_ids: Sequence[int],
) -> bool:
    """Mask byte tokens that would corrupt the trailing UTF-8 buffer.

    Returns ``True`` when byte-level masking was applied (tokenizer has merge
  bytes in ``id_to_token``).
    """
    id_to_token = getattr(tokenizer, "id_to_token", None)
    if id_to_token is None:
        return False
    if not any(isinstance(token, bytes) for token in id_to_token.values()):
        return False

    prefix = _trailing_byte_prefix(tokenizer, token_ids)
    for token_id, token in id_to_token.items():
        if token_id < 0 or token_id >= next_logits.numel():
            continue
        if not isinstance(token, bytes):
            continue
        if not _utf8_continuation_ok(prefix, token):
            next_logits[token_id] = float("-inf")
    return True


def apply_generation_sampling_masks(
    next_logits: torch.Tensor,
    model: NovelLM,
    tokenizer: Any,
    *,
    eos_id: Optional[int] = None,
    generated_token_count: int = 0,
    min_new_tokens: int = 0,
    stop_on_eos: bool = True,
) -> None:
    """Mask logits so PAD and BOS cannot be sampled during generation."""
    pad_id = _special_token_id(tokenizer, PAD_TOKEN)
    bos_id = _special_token_id(tokenizer, BOS_TOKEN)
    if 0 <= model.config.pad_token_id < next_logits.numel():
        next_logits[model.config.pad_token_id] = float("-inf")
    if pad_id is not None and 0 <= pad_id < next_logits.numel():
        next_logits[pad_id] = float("-inf")
    if bos_id is not None and 0 <= bos_id < next_logits.numel():
        next_logits[bos_id] = float("-inf")

    if (
        stop_on_eos
        and eos_id is not None
        and generated_token_count < min_new_tokens
        and 0 <= eos_id < next_logits.numel()
    ):
        next_logits[eos_id] = float("-inf")


def decode_generated_tokens(tokenizer: Any, token_ids: List[int]) -> str:
    """Decode generated token IDs into prose with SEP paragraph boundaries.

    PAD, BOS, and EOS are omitted from the returned text. SEP flushes the
    current byte buffer and inserts :data:`GENERATED_PARAGRAPH_BREAK`.
    """
    if not token_ids:
        return ""

    id_to_token = getattr(tokenizer, "id_to_token", None)
    if id_to_token is None:
        return tokenizer.decode(token_ids)

    pad_id = _special_token_id(tokenizer, PAD_TOKEN)
    bos_id = _special_token_id(tokenizer, BOS_TOKEN)
    eos_id = _special_token_id(tokenizer, EOS_TOKEN)
    sep_id = _special_token_id(tokenizer, SEP_TOKEN)
    prose_specials = {
        token_id
        for token_id in (pad_id, bos_id, eos_id)
        if token_id is not None
    }

    parts: List[str] = []
    byte_segment: List[int] = []

    def flush_byte_segment() -> None:
        if not byte_segment:
            return
        parts.append(tokenizer.decode(tuple(byte_segment)))
        byte_segment.clear()

    for token_id in token_ids:
        if token_id in prose_specials:
            flush_byte_segment()
            continue
        if sep_id is not None and token_id == sep_id:
            flush_byte_segment()
            parts.append(GENERATED_PARAGRAPH_BREAK)
            continue
        if token_id not in id_to_token:
            raise TokenizerError("Unknown token ID {}.".format(token_id))
        token = id_to_token[token_id]
        if isinstance(token, bytes):
            byte_segment.append(token_id)
            continue
        flush_byte_segment()

    flush_byte_segment()
    return "".join(parts)


def load_model_for_generation(
    checkpoint_path: Union[str, Path],
    *,
    tokenizer: Optional[Any] = None,
    tokenizer_path: Optional[Union[str, Path]] = None,
    device: str = "auto",
) -> Tuple[NovelLM, Dict[str, Any]]:
    """Load a trained NovelLM checkpoint for inference.

    Args:
        checkpoint_path: Path to a saved ``novellm-transformer-checkpoint``.
        tokenizer: Optional loaded tokenizer to validate against the checkpoint.
        tokenizer_path: Path to the tokenizer JSON file used to build identity.
            Required when ``tokenizer`` is provided.
        device: Target device (``"auto"``, ``"cpu"``, or ``"mps"``).

    Returns:
        Tuple of ``(model, checkpoint_payload)`` with the model on ``device``
        in evaluation mode.
    """
    payload = read_transformer_checkpoint(checkpoint_path)
    model_config = TransformerConfig(**payload["model_config"])
    if tokenizer is not None:
        if tokenizer_path is None:
            raise ValueError(
                "tokenizer_path is required when tokenizer is provided so the "
                "checkpoint tokenizer_identity can be validated."
            )
        current_identity = tokenizer_identity_from_artifact(
            tokenizer_path, tokenizer=tokenizer
        )
        validate_generation_tokenizer_identity(
            payload["tokenizer_identity"], current_identity
        )
        if current_identity["vocab_size"] != model_config.vocab_size:
            raise ValueError(
                "Tokenizer vocab_size ({}) does not match checkpoint model vocab_size ({}).".format(
                    current_identity["vocab_size"], model_config.vocab_size
                )
            )
    resolved_device = select_device(device)
    model = NovelLM(model_config)
    model.load_state_dict(payload["model_state"])
    model.to(resolved_device)
    model.eval()
    return model, payload


def _window_extends_previous(previous: Sequence[int], current: Sequence[int]) -> bool:
    return len(current) == len(previous) + 1 and list(current[:-1]) == list(previous)


def _window_rotated_prefix(previous: Sequence[int], current: Sequence[int]) -> bool:
    """True when the context window slid left and gained one new tail token."""
    return (
        len(previous) > 0
        and len(current) == len(previous)
        and list(current[:-1]) == list(previous[1:])
    )


def _logits_for_next_token(
    model: NovelLM,
    window: List[int],
    *,
    past_key_values: Optional[List[LayerKeyValue]],
    last_window: Optional[List[int]],
    input_buffer: torch.Tensor,
    max_seq_len: int,
) -> Tuple[torch.Tensor, List[LayerKeyValue], List[int]]:
    """Return next-token logits and updated KV cache for ``window``."""
    if past_key_values is not None and last_window is not None:
        if _window_extends_previous(last_window, window):
            token_id = window[-1]
            position_offset = len(window) - 1
            input_buffer[0, 0] = token_id
            logits, past_key_values = model.forward_with_kv_cache(
                input_buffer[:, :1],
                past_key_values,
                position_offset=position_offset,
            )
            return logits[0, -1, :], past_key_values, list(window)

        if _window_rotated_prefix(last_window, window):
            past_key_values = None

    width = len(window)
    row = input_buffer[0]
    for index, token_id in enumerate(window):
        row[index] = token_id
    logits, past_key_values = model.forward_with_kv_cache(
        input_buffer[:, :width],
        None,
        position_offset=0,
    )
    return logits[0, -1, :], past_key_values, list(window)


def generate_text(
    model: NovelLM,
    tokenizer: Any,
    prompt: str,
    config: Optional[GenerationConfig] = None,
) -> GenerationResult:
    """Generate text autoregressively from a prompt using a NovelLM model.

    Preserves the model's training/evaluation mode and never modifies model
    parameters or global RNG state.
    """
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a str.")
    _validate_model_and_tokenizer(model, tokenizer)
    if config is None:
        config = GenerationConfig()
    elif not isinstance(config, GenerationConfig):
        raise TypeError("config must be a GenerationConfig or None.")

    prompt_ids: List[int] = list(tokenizer.encode(prompt))
    prompt_token_count = len(prompt_ids)
    max_seq_len = model.config.max_seq_len

    prompt_truncated = prompt_token_count > max_seq_len
    if prompt_truncated:
        context_ids: List[int] = prompt_ids[-max_seq_len:]
    else:
        context_ids = list(prompt_ids)

    bos_id = _special_token_id(tokenizer, BOS_TOKEN)
    eos_id = _special_token_id(tokenizer, EOS_TOKEN)

    if not context_ids:
        if bos_id is None:
            raise ValueError(
                "Cannot generate from an empty prompt when the tokenizer has no BOS token."
            )
        context_ids = [bos_id]

    try:
        model_device = next(model.parameters()).device
    except StopIteration:
        model_device = torch.device("cpu")

    generator = make_generator(config.seed)
    generated_ids: List[int] = []
    stopped_on_eos = False

    was_training = model.training
    model.eval()
    input_buffer = torch.empty(
        (1, max_seq_len), dtype=torch.long, device=model_device
    )
    past_key_values: Optional[List[LayerKeyValue]] = None
    cached_window: Optional[List[int]] = None
    try:
        with torch.inference_mode():
            for _ in range(config.max_new_tokens):
                window = context_ids[-max_seq_len:]
                next_logits, past_key_values, cached_window = _logits_for_next_token(
                    model,
                    window,
                    past_key_values=past_key_values,
                    last_window=cached_window,
                    input_buffer=input_buffer,
                    max_seq_len=max_seq_len,
                )
                next_logits = next_logits.clone()

                apply_generation_sampling_masks(
                    next_logits,
                    model,
                    tokenizer,
                    eos_id=eos_id,
                    generated_token_count=len(generated_ids),
                    min_new_tokens=config.min_new_tokens,
                    stop_on_eos=config.stop_on_eos,
                )
                if config.mask_invalid_utf8_bytes:
                    apply_utf8_byte_continuation_mask(
                        next_logits, tokenizer, window
                    )
                apply_repetition_penalty(
                    next_logits,
                    window,
                    penalty=config.repetition_penalty,
                )
                apply_no_repeat_ngram(
                    next_logits,
                    window,
                    ngram_size=config.no_repeat_ngram_size,
                )

                next_id = sample_next_token(
                    next_logits,
                    temperature=config.temperature,
                    top_k=config.top_k,
                    top_p=config.top_p,
                    greedy=config.greedy,
                    generator=generator,
                )

                if config.stop_on_eos and eos_id is not None and next_id == eos_id:
                    stopped_on_eos = True
                    break

                generated_ids.append(next_id)
                context_ids.append(next_id)
    finally:
        model.train(was_training)

    generated_text = decode_generated_tokens(tokenizer, generated_ids)
    return GenerationResult(
        prompt=prompt,
        generated_text=generated_text,
        text=prompt + generated_text,
        prompt_token_count=prompt_token_count,
        generated_token_count=len(generated_ids),
        prompt_truncated=prompt_truncated,
        stopped_on_eos=stopped_on_eos,
        device=str(model_device),
    )