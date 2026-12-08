"""Run fixed literary prompts through generation and collect surface metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from novellm.evaluation.literary import (
    FIXED_LITERARY_PROMPTS,
    evaluate_generated_text,
)
from novellm.generation.config import GenerationConfig
from novellm.generation.generator import GenerationResult, generate_text
from novellm.model import NovelLM


@dataclass(frozen=True)
class LiteraryGenerationSample:
    """One fixed-prompt generation run and its metrics."""

    name: str
    category: str
    prompt: str
    result: GenerationResult
    metrics: Dict[str, float]


@dataclass(frozen=True)
class LiteraryGenerationBenchmark:
    """Aggregate report over :data:`FIXED_LITERARY_PROMPTS`."""

    samples: Tuple[LiteraryGenerationSample, ...]
    summary: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "summary": dict(self.summary),
            "samples": [
                {
                    "name": sample.name,
                    "category": sample.category,
                    "prompt": sample.prompt,
                    "generated_text": sample.result.generated_text,
                    "generated_token_count": sample.result.generated_token_count,
                    "stopped_on_eos": sample.result.stopped_on_eos,
                    "metrics": dict(sample.metrics),
                }
                for sample in self.samples
            ],
        }


def _mean_metric(samples: List[LiteraryGenerationSample], key: str) -> float:
    if not samples:
        return 0.0
    return float(sum(sample.metrics[key] for sample in samples)) / float(len(samples))


def benchmark_literary_generation(
    model: NovelLM,
    tokenizer: Any,
    config: Optional[GenerationConfig] = None,
) -> LiteraryGenerationBenchmark:
    """Generate from every fixed literary prompt and compute prose metrics."""
    if config is None:
        config = GenerationConfig()
    samples: List[LiteraryGenerationSample] = []
    for entry in FIXED_LITERARY_PROMPTS:
        result = generate_text(model, tokenizer, entry.prompt, config)
        metrics = evaluate_generated_text(result.generated_text)
        samples.append(
            LiteraryGenerationSample(
                name=entry.name,
                category=entry.category,
                prompt=entry.prompt,
                result=result,
                metrics=metrics,
            )
        )
    mean_tokens = (
        float(sum(sample.result.generated_token_count for sample in samples))
        / float(len(samples))
        if samples
        else 0.0
    )
    summary = {
        "prompt_count": float(len(samples)),
        "mean_generated_tokens": mean_tokens,
        "mean_distinct_1": _mean_metric(samples, "distinct_1"),
        "mean_distinct_2": _mean_metric(samples, "distinct_2"),
        "mean_repeated_3gram_rate": _mean_metric(samples, "repeated_3gram_rate"),
        "eos_stop_rate": float(
            sum(1 for sample in samples if sample.result.stopped_on_eos)
        )
        / float(len(samples)),
    }
    return LiteraryGenerationBenchmark(
        samples=tuple(samples), summary=summary
    )