"""Training demonstrations, configuration, batching, and training engines.

The M1.4 neural-bigram engine remains available from
:mod:`novellm.training.config` and :mod:`novellm.training.engine`.  The M3.4
Transformer training API is exported here for convenience.
"""

from novellm.training.checkpoint import (
    CHECKPOINT_FORMAT,
    CHECKPOINT_FORMAT_VERSION,
    assert_checkpoint_compatible,
    checkpoint_metadata_summary,
    dataset_fingerprint,
    dataset_identity,
    metadata_json,
    read_transformer_checkpoint,
    save_transformer_checkpoint,
    tokenizer_identity,
)
from novellm.training.optimizer import build_adamw_optimizer, unique_trainable_parameters
from novellm.training.reproducibility import (
    capture_rng_state,
    restore_rng_state,
    seed_everything,
)
from novellm.training.scheduler import WarmupCosineScheduler
from novellm.training.transformer_config import TransformerTrainingConfig
from novellm.training.transformer_engine import (
    TransformerTrainingEngine,
    build_transformer_engine,
    build_transformer_model,
    load_transformer_engine,
    safe_perplexity,
    transformer_model_config,
)

__all__ = [
    "CHECKPOINT_FORMAT",
    "CHECKPOINT_FORMAT_VERSION",
    "TransformerTrainingConfig",
    "TransformerTrainingEngine",
    "WarmupCosineScheduler",
    "assert_checkpoint_compatible",
    "build_adamw_optimizer",
    "build_transformer_engine",
    "build_transformer_model",
    "capture_rng_state",
    "checkpoint_metadata_summary",
    "dataset_fingerprint",
    "dataset_identity",
    "load_transformer_engine",
    "metadata_json",
    "read_transformer_checkpoint",
    "restore_rng_state",
    "safe_perplexity",
    "save_transformer_checkpoint",
    "seed_everything",
    "tokenizer_identity",
    "transformer_model_config",
    "unique_trainable_parameters",
]
