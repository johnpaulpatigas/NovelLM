# NovelLM Development Status

- **Completed**: M3.5 Autoregressive Text Generation (`novellm.generation`)
- **In Progress / Implemented Infrastructure**: M3.6 Literary Language Learning and Generation
  - Added `TransformerConfig.for_novellm_literary_small()` (`d_model=256`, `n_heads=8`, `d_ff=1024`, `n_layers=4`, `max_seq_len=256`).
  - Added explicit `best.pt` validation checkpointing and `tokens_per_second` throughput logging in `novellm.training.transformer_engine`.
  - Added `novellm.evaluation.literary` with fixed literary prompts, lexical diversity/repetition metrics, and n-gram memorization overlap checks.
  - **Fourteen-book local run (paragraph windows)**: `m3.6-fourteen-book-paragraph-v1/best.pt` (**20 epochs**, 7900 optimizer updates, **best validation loss ~5.04**, perplexity ~154). Generation is syntactically noisy but not a decoding bug — cross-entropy is still far above the ~8.32 random-guess baseline for vocab 4096, yet well above the ~3–4 range where continuations start to read as English.
  - **Apple Silicon training throughput**: use `transformer probe-mps` and train/resume with `--mps-optimize` (probes MPS memory, micro-batch **56** + accumulation **2** on MacBook Air vs legacy **4×28**; ~**30–45%** faster optimizer steps on the fourteen-book model while keeping effective batch **112**).
  - **Recommended next local steps**:
    1. **Train longer** (resume from checkpoint): aim for validation loss below ~4.0 before expecting literary quality; epoch-10 train loss (~4.77) was still above validation, so more updates should help.
    2. **Benchmark instead of eyeballing one prompt**: `python -m novellm transformer benchmark-generation --checkpoint … --tokenizer … --device mps`
    3. **Sampling for weak checkpoints** (shorthand): add `--literary-sampling --continuation-only` (sets top-p, repetition-penalty, top-k, 3-gram blocking, and minimum length before EOS when unset, plus UTF-8 byte masking). Example:

       ```bash
       python -m novellm transformer generate \
         --checkpoint ~/Developer/NovelLM-Corpus/checkpoints/m3.6-fourteen-book-paragraph-v1/best.pt \
         --tokenizer ~/Developer/NovelLM-Corpus/tokenizers/bpe-4096-fourteen-book-literary.json \
         --prompt "Mara found the letter beneath the floorboards…" \
         --max-new-tokens 250 --temperature 0.8 --seed 42 --device mps \
         --literary-sampling --continuation-only
       ```

       Metadata and val-loss hints print on **stderr**; stdout is prose only.
    4. **Debug a single prompt**: `python scripts/diagnose_checkpoint_predictions.py --checkpoint … --tokenizer … --device mps`
