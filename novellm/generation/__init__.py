"""Autoregressive text generation for NovelLM (M3.5)."""

from novellm.generation.config import GenerationConfig
from novellm.generation.generator import (
    GENERATED_PARAGRAPH_BREAK,
    GenerationResult,
    apply_generation_sampling_masks,
    decode_generated_tokens,
    generate_text,
    load_model_for_generation,
)
from novellm.generation.sampling import (
    apply_no_repeat_ngram,
    apply_repetition_penalty,
    make_generator,
    sample_next_token,
)

__all__ = [
    "GENERATED_PARAGRAPH_BREAK",
    "GenerationConfig",
    "GenerationResult",
    "apply_generation_sampling_masks",
    "apply_no_repeat_ngram",
    "apply_repetition_penalty",
    "decode_generated_tokens",
    "generate_text",
    "load_model_for_generation",
    "make_generator",
    "sample_next_token",
]
