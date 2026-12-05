"""Autoregressive text generation for NovelLM."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch

from novellm.generation.config import GenerationConfig
from novellm.generation.sampling import make_generator, sample_next_token
from novellm.model import NovelLM, TransformerConfig
from novellm.tokenizer.special_tokens import BOS_TOKEN, EOS_TOKEN, PAD_TOKEN
from novellm.training.checkpoint import read_transformer_checkpoint
from scripts.environment import select_device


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
        except KeyError:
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


def load_model_for_generation(
    checkpoint_path: Union[str, Path],
    *,
    tokenizer: Optional[Any] = None,
    device: str = "auto",
) -> Tuple[NovelLM, Dict[str, Any]]:
    """Load a trained NovelLM checkpoint for inference.

    Args:
        checkpoint_path: Path to a saved ``novellm-transformer-checkpoint``.
        tokenizer: Optional loaded tokenizer to validate vocabulary compatibility.
        device: Target device (``"auto"``, ``"cpu"``, or ``"mps"``).

    Returns:
        Tuple of ``(model, checkpoint_payload)`` with the model on ``device``
        in evaluation mode.
    """
    payload = read_transformer_checkpoint(checkpoint_path)
    model_config = TransformerConfig(**payload["model_config"])
    if tokenizer is not None:
        vocab_size = getattr(tokenizer, "vocab_size", None)
        if vocab_size != model_config.vocab_size:
            raise ValueError(
                "Tokenizer vocab_size ({}) does not match checkpoint model vocab_size ({}).".format(
                    vocab_size, model_config.vocab_size
                )
            )
    resolved_device = select_device(device)
    model = NovelLM(model_config)
    model.load_state_dict(payload["model_state"])
    model.to(resolved_device)
    model.eval()
    return model, payload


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
    pad_id = _special_token_id(tokenizer, PAD_TOKEN)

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
    try:
        with torch.no_grad():
            for _ in range(config.max_new_tokens):
                window = context_ids[-max_seq_len:]
                input_tensor = torch.tensor(
                    [window], dtype=torch.long, device=model_device
                )
                logits = model(input_tensor)
                next_logits = logits[0, -1, :].clone()

                # Never generate padding tokens as ordinary text.
                next_logits[model.config.pad_token_id] = float("-inf")
                if pad_id is not None and 0 <= pad_id < next_logits.numel():
                    next_logits[pad_id] = float("-inf")

                next_id = sample_next_token(
                    next_logits,
                    temperature=config.temperature,
                    top_k=config.top_k,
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

    generated_text = tokenizer.decode(generated_ids) if generated_ids else ""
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
