# PROGRESS

## Milestone status

| Milestone | Status | Key result |
|---|---|---|
| M0.1 Repo scaffolding | ✅ Done (2026-11-17) | `pip install -r requirements.txt` OK; `pytest` 2 passed |
| M0.2 Char tokenizer + Shakespeare | ✅ Done (2026-11-18) | round-trip on full 1.1M-char corpus OK; vocab 65; train 1,003,854 / val 111,540 tokens; `pytest` 3 passed |
| M0.3 Bigram baseline | ✅ Done (2026-11-18) | val 4.1744 → **2.4894** in 3000 iters (~10 s CPU); letter-like samples; `pytest` 5 passed |
| M0.4 GPT model | ✅ Done (2026-11-18) | shapes, causal mask (manual + flash), flash==manual, single-batch overfit (<0.05), sampling filters: 6 tests pass. GPT-2 config w/ vocab 50257 = **124,439,808 params** (matches GPT-2 124M exactly) |
| M0.5 Training loop | ✅ Done (2026-11-18) | CPU tiny config: val 4.17 → **1.9188** in 92 s (target < 2.0); exact-resume test passes (bit-identical weights); `pytest` 14 passed. GPU run of `char_shakespeare.yaml` (target < 1.6) pending — needs Colab |
| M1.1 BPE tokenizer | ✅ Done (2026-11-18) | 256 merges on Shakespeare in 7.9 s; merges `' t','he',' a',…,' the'(#11)…'self',' king'`; val round-trip OK; 1.88 chars/token (vs GPT-2's 3.09); **our encoder + GPT-2 merges == tiktoken** token-for-token (incl. Hindi, emoji); `pytest` 16 passed |
| M1.2 FineWeb-Edu pipeline | ✅ Done (2026-11-18) | 50M-token mini version prepared in 76 s: 47,453 docs, ~1,054 tok/doc, train 25M+20M shards, val 5M; loads + decodes correctly; sharded random + sequential (DDP-aware, resumable) loaders tested; `pytest` 19 passed |
| M1.3 GPT-2 124M | ⏳ Next | |
| M1.4 Ablations | — | |
| M1.5 Evaluation | — | |

## Environment (dev laptop)
- Windows 11, Python 3.13.7, torch 2.15.0+cpu, 10 CPU threads, no GPU → GPU work goes to Colab/Kaggle.

## Decisions
- **Repo root = this folder** (`C:\MANANLLM`), not a `mini-llm/` subfolder; same layout otherwise.
- **Files are created in the milestone that needs them**, not as empty placeholders. M0.1 created only
  `utils.py`, its test, and the repo plumbing; `configs/`, `scripts/`, `notebooks/`, `docs/data_cards.md`,
  `docs/experiments.md` appear with M0.2+.
- **Packaging:** minimal `pyproject.toml` + `-e .` inside `requirements.txt`, so one `pip install -r` gives an
  importable `minillm` package (needed for `python -m minillm.<module>`).
- **wandb not in requirements** (optional, heavy). Install manually if wanted.
- **Config overrides** (`--key=value`) parse values with `ast.literal_eval`; unknown keys raise `KeyError`.
- **Checkpoint helpers** deferred to M0.5 (when the training loop needs them).
- **M0.2:** Shakespeare vocab built from the full text (train+val) — only the character *set* is shared, so no
  content leakage, and val can't hit an unknown character. Split is positional (last 10% = val), not random.
- **M0.2:** Data lives in `data/shakespeare_char/`; `prepare_shakespeare.py` skips the download if `input.txt` exists.
- **M0.3:** Bigram lives in its own `src/minillm/bigram.py` (model + minimal loop); hyperparameters as in-code
  defaults with CLI overrides, no YAML (it's a 10-second baseline). Table is zero-initialized so step-0 loss is
  exactly ln(V), a checkable invariant (tested).
- **M0.4:** Parameter names mirror OpenAI GPT-2 (`transformer.wte`, `h.N.attn.c_attn`, ...) and math matches it
  (tanh-GELU, LayerNorm eps 1e-5, fused QKV) so M1.5 can load GPT-2 weights directly. Causal mask is built per
  forward pass (no T×T buffer stored per layer). `generate(temperature=0)` = greedy.
- **M0.5:** Mixed precision is `dtype: auto` → bf16 on Ampere+ GPUs, **fp16 + GradScaler on older GPUs (T4)**,
  fp32 on CPU. Plan only says bf16/fp32; fp16 was added because free Colab/Kaggle give T4s, which have no fast bf16.
- **M0.5:** Checkpoint = latest only (`out_dir/ckpt.pt`), saved atomically at every eval, includes RNG states.
  `--resume=True` with no checkpoint starts fresh, so one command works for first start *and* restart after preemption.
- **M0.5:** Batches are fetched synchronously inside the micro-step loop (no prefetch) so RNG order is identical
  on resume. Async prefetch can come later if the GPU is ever waiting on data.
- **M0.5:** `estimate_loss` lives in `train.py`; `bigram.py` imports it (removed its copy). The `sample.py` test lives
  in `tests/test_train_smoke.py` (it reuses the checkpoint that test trains) instead of a separate `test_sample.py`.
- **M1.1:** Own BPE encodes with a bytes→rank table (tiktoken's algorithm), so the *same* encoder can load GPT-2's
  real ranks via `BPETokenizer.from_tiktoken("gpt2")`; matching tiktoken's IDs exactly is the correctness test.
  Training dedups identical chunks (count once × frequency) to stay fast in pure Python. No special tokens in our
  BPE (training uses tiktoken, which handles `<|endoftext|>`). `regex` added to requirements (imported directly).
- **M1.2:** Tokenization parallelism via tiktoken's threaded `encode_ordinary_batch` instead of `multiprocessing`
  (tiktoken's Rust core releases the GIL; avoids Windows multiprocessing pitfalls). Plan said "multiprocessing".
- **M1.2:** Split layout: `val_000000.bin` = first `--val_tokens` of the stream, then `train_NNNNNN.bin`. Overflowing
  documents are truncated at shard ends (no doc in both splits). Mini run used 45M train + 5M val = 50M total.
- **M1.2:** `load_split` always returns a list of memmaps (`<split>.bin` or `<split>_*.bin`); `train.py` gained
  `data_order: random | sequential` (sequential saves its position in the checkpoint; resume test covers both).
- **M1.2:** Full 10B-token preparation **not run** (needs ~20 GB disk); per plan this needs the user's OK. For Colab,
  2.5B tokens (~5 GB) is the practical size (fits on Google Drive).
- **2026-11-18:** User asked to run straight through to the end of Phase 1 without per-milestone approval,
  stopping only if something breaks, leaves the plan, or is unexpected.

## Open issues
- PyYAML parses `6e-4` as a string — write floats in YAML as `6.0e-4` (documented in `load_config`).
