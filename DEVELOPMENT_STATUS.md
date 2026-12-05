# NovelLM Development Status

- **Completed**: M3.5 Autoregressive Text Generation (`novellm.generation`)
- **In Progress / Implemented Infrastructure**: M3.6 Literary Language Learning and Generation
  - Added `TransformerConfig.for_novellm_literary_small()` (`d_model=256`, `n_heads=8`, `d_ff=1024`, `n_layers=4`, `max_seq_len=256`).
  - Added explicit `best.pt` validation checkpointing and `tokens_per_second` throughput logging in `novellm.training.transformer_engine`.
  - Added `novellm.evaluation.literary` with fixed literary prompts, lexical diversity/repetition metrics, and n-gram memorization overlap checks.
  - **Pending local corpus run**: The user's two-novel EPUB corpus and `m3.6-pilot` artifacts are outside Git and not present in this workspace; full-corpus training and before/after generation comparison must be executed locally where the corpus resides.
