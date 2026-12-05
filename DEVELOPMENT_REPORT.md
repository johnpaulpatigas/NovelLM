# NovelLM Development Report

## M3.6: Literary Language Learning and Generation

### 1. Assessment of `m3.6-pilot`
- **Observed pilot metrics**: 276,549 BPE-2048 tokens (2 novels, ~175,588 words), `d_model=128`, `n_heads=4`, `d_ff=512`, `n_layers=2`, `max_seq_len=128` (677,376 parameters), 193 optimizer updates (~256,700 tokens), final train loss `7.051715`, val loss `6.950688`, val perplexity `1043.867710`.
- **Root causes**:
  1. **Severe under-training**: Uniform random guessing over `vocab_size=2048` has cross-entropy `ln(2048) = 7.6246`. 193 updates (< 1 epoch) is far too brief to learn English word formation or syntax from random initialization.
  2. **Limited capacity & context**: 677k parameters and 128-token context (~90 words) restrict syntactic and paragraph-level coherence.
  3. **Missing best-checkpoint selection & literary evaluation**: Only `latest.pt` was saved, and no standardized literary/memorization evaluation suite existed.

### 2. Implemented Changes
- **Model configuration** (`novellm/model/config.py`): Added `TransformerConfig.for_novellm_literary_small()` (`d_model=256, n_heads=8, d_ff=1024, n_layers=4, max_seq_len=256, dropout=0.1`).
- **Training engine** (`novellm/training/transformer_engine.py`): Added `best.pt` saving on validation loss improvement and `tokens_per_second` in update logs.
- **Literary evaluation** (`novellm/evaluation/literary.py`): Added `FIXED_LITERARY_PROMPTS`, `distinct_ngram_ratio`, `repeated_ngram_rate`, `ngram_overlap_rate`, and `evaluate_generated_text`.

### 3. Long-Form Novel-Writing Roadmap
Fixed-context (256-token) Transformers cannot maintain manuscript-scale coherence alone. Future milestones toward complete novel generation require:
- Character consistency & relationship tracking
- Setting continuity & scene/chapter transitions
- Plot & subplot progression with long-range narrative memory
- Consistent literary voice and coherent endings
