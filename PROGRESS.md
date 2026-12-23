# PROGRESS

## Milestone status

| Milestone | Status | Key result |
|---|---|---|
| M0.1 Repo scaffolding | ✅ Done (2026-11-17) | `pip install -r requirements.txt` OK; `pytest` 2 passed |
| M0.2 Char tokenizer + Shakespeare | ✅ Done (2026-11-18) | round-trip on full 1.1M-char corpus OK; vocab 65; train 1,003,854 / val 111,540 tokens; `pytest` 3 passed |
| M0.3 Bigram baseline | ✅ Done (2026-11-18) | val 4.1744 → **2.4894** in 3000 iters (~10 s CPU); letter-like samples; `pytest` 5 passed |
| M0.4 GPT model | ✅ Done (2026-11-18) | shapes, causal mask (manual + flash), flash==manual, single-batch overfit (<0.05), sampling filters: 6 tests pass. GPT-2 config w/ vocab 50257 = **124,439,808 params** (matches GPT-2 124M exactly) |
| M0.5 Training loop | ✅ Done (2026-11-18) | CPU tiny config: val 4.17 → **1.9188** in 92 s (target < 2.0); exact-resume test passes (bit-identical weights); `pytest` 14 passed. **GPU run (Kaggle T4): val 1.4689** (target < 1.6; nanoGPT reference 1.4697) in 6.6 min, after cutting the config to 2,000 steps (5,000 overfits: val 1.48 → 1.73) |
| M1.1 BPE tokenizer | ✅ Done (2026-11-18) | 256 merges on Shakespeare in 7.9 s; merges `' t','he',' a',…,' the'(#11)…'self',' king'`; val round-trip OK; 1.88 chars/token (vs GPT-2's 3.09); **our encoder + GPT-2 merges == tiktoken** token-for-token (incl. Hindi, emoji); `pytest` 16 passed |
| M1.2 FineWeb-Edu pipeline | ✅ Done (2026-11-18) | 50M-token mini version prepared in 76 s: 47,453 docs, ~1,054 tok/doc, train 25M+20M shards, val 5M; loads + decodes correctly; sharded random + sequential (DDP-aware, resumable) loaders tested; `pytest` 19 passed |
| M1.3 GPT-2 124M | ✅ Done (2026-11-21) | 2.5B FineWeb-Edu tokens (4,768 steps) on Kaggle 2× T4, 20.3 h over 4 sessions: **val 11.01 → 3.351** (target ≈ 3.5). vs OpenAI GPT-2 124M (fp32): val 3.308 vs 3.264, **ARC-Easy 0.472 vs 0.438** (bar met), LAMBADA 0.193 vs 0.326 (missed: little fiction in FineWeb-Edu). Details in experiments.md (E1.3b) |
| M1.4 Ablations | ✅ Done (2026-11-18) | 7 variants × 3 seeds (char-level, CPU, paired). Δ val vs GPT-2 baseline (1.835): **RoPE −0.163**, **SwiGLU −0.098**, **QK-norm −0.065**, RMSNorm −0.001 (noise), GQA +0.016; **RoPE+RMSNorm+SwiGLU −0.259** (val 1.576). Table + conclusions in `docs/experiments.md` |
| M1.5 Evaluation | ✅ Done (2026-11-18) | `eval.py`: val loss, perplexity, **ARC-Easy + LAMBADA** (replace HellaSwag, DMCA'd). OpenAI GPT-2 weights in our code: **logits match Hugging Face (max diff 2.37e-4, argmax 100%)**; FineWeb-Edu val **3.2643**, ARC-Easy **0.4381**, LAMBADA **0.3256** / ppl 40.1 = exactly lm-eval-harness's GPT-2 numbers. Bars for our 124M. `pytest` 32 passed |
| M2.1 Chat format | ✅ Done (2026-11-18) | `chat.py`: `<|user|>`/`<|assistant|>`/`<|end|>` = IDs 50257-50259; template, loss mask (only assistant text + its `<|end|>` trained; user tokens = -100, tested), `add_chat_tokens` (grows GPT-2's 50,257-row tied embedding, new rows = mean embedding), `generate(stop_token=)`, `reply()`. `pytest` 35 passed |
| M2.2 SFT | ✅ Done (2026-11-18) | `sft.py` + `prepare_sft_data.py` (Dolly-15k, CC BY-SA 3.0: 14,515 train / 296 val). CPU demo on GPT-2 124M (0.18 epochs, 36 min): held-out loss 2.95 → **2.63**; on 50 held-out prompts the model ends its turn **82%** of the time (base: 0%), echoes the prompt 0% (base: 24%), median answer 21 tokens (base: always cut at 128). Right format, weak content (expected at 124M). `pytest` 36 passed |
| M2.3 DPO | ✅ Done (2026-11-18) | `dpo.py` (DPO loss from scratch, frozen reference, resumable) + `prepare_dpo_data.py` (UltraFeedback binarized, MIT: 29,505 train / 964 val pairs <= 512 tokens). CPU demo, 400 pairs on top of E2.2's SFT model: held-out **reward margin 0 → +0.253 → +0.302**, reward accuracy **63%**, val loss 0.693 → 0.614; answers ~2x longer (median 21 → 40 tokens: DPO length bias). SFT-vs-DPO samples in experiments.md (E2.3). `pytest` 40 passed |
| M2.4 Demo | ✅ Done (2026-11-18) | `python -m minillm.app --ckpt=...` serves a Gradio chat on 127.0.0.1:7860 (local only, analytics off). Verified in a browser: multi-turn chat works end to end |
| S1 Llama-style 253M (scale-up 1/3) | ✅ Done (2026-11-30) | `configs/llama_250m.yaml`: 16 layers × 1024, RoPE + RMSNorm + SwiGLU, 253,133,824 params; 9,650 steps = 5.06B FineWeb-Edu tokens the 124M never saw (`prepare_fineweb.py --skip_tokens`, tested: skipping reproduces the next shard byte for byte). CPU test: trains, saves (3.0 GB), resumes. Kaggle: ~87 GPU-h on 2× T4. **9 sessions, ~86 GPU-h: val 3.005, ARC-Easy 0.535, LAMBADA 0.257** (124M: 3.308 / 0.472 / 0.193; GPT-2 medium 355M: 2.987 / 0.491 / 0.430); see E3.1, E3.0 |
| S1b 253M continuation (E3.5) | 🔄 In progress (from 2026-12-05) | 23.5B new tokens (85% FineWeb-Edu, 7.5% each PG-19 and stories), 44,800 steps, WSD lr 2e-4. **Step 20,158 (45%) after 20 sessions: in-training val 3.0465 → 3.0355** (peak 3.1365 at step 1,600 while the lr re-warmed; low 3.0301 at step 19,900). See E3.5 |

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
- **M1.3:** `grad_accum_steps` is the *total* across GPUs (each GPU does `grad_accum_steps / world_size`), so
  tokens/step = 524,288 regardless of GPU count. Only rank 0 evaluates/samples/saves (with the unwrapped model).
  DDP resume re-seeds each rank (`seed + rank + step`) instead of restoring RNG (only rank 0's RNG is saved);
  bit-exact resume is single-GPU only. Fine: the 124M run uses sequential data and no dropout.
- **M1.3:** `torchrun` **does not work on Windows** with torch 2.15 (its launcher requires libuv, which the Windows wheel
  lacks, and ignores `USE_LIBUV=0`). Irrelevant for Linux GPU boxes/Colab/Kaggle. The DDP code path is tested on
  Windows by spawning 2 gloo processes with the same env vars torchrun sets. Found and fixed: `ReduceOp.AVG` is
  NCCL-only → use SUM / world.
- **M1.3:** Colab path = 2.5B tokens (~5 GB of shards) + checkpoints on Google Drive, resume after every disconnect.
  The notebook needs the repo on GitHub (or uploaded to Drive); **pushing to GitHub is the user's call**.
  `.gitattributes` forces LF for `*.sh` so `run_cloud.sh` works if the repo is copied from Windows.
- **M1.3:** Not run here: full GPU training (plan: "user runs full training on GPU"). Throughput/MFU numbers come from
  that run.
- **2026-11-18:** User asked to run straight through to the end of Phase 1 without per-milestone approval,
  stopping only if something breaks, leaves the plan, or is unexpected.

- **M1.4:** Architecture switches in `GPTConfig` (`pos_emb`, `norm`, `mlp`, `n_kv_head`, `qk_norm`); defaults = exact
  GPT-2, so checkpoints, GPT-2 weight loading and all earlier results are unchanged. RMSNorm uses PyTorch's built-in
  `nn.RMSNorm`. SwiGLU hidden = 8/3·C (rounded to ×8) to match the GELU MLP's parameter count (tested within 2%).
- **M1.4:** Ablations run on **char-level Shakespeare on CPU**, not FineWeb: the CPU does ~2.2k tok/s with the 50k-vocab
  head, too slow for a meaningful FineWeb budget. Caveat: small-scale char-level results may not transfer 1:1 to 124M.
  Fair comparison: `train.py` now re-seeds after model init (same seed ⇒ same batches for every architecture) and
  evaluates on fixed batches (fixed-seed generator), so per-seed paired deltas cancel most of the noise.
- **M1.5:** `transformers` added (GPT-2 reference + weight loading). Val loss is computed deterministically over the
  first N val tokens in back-to-back windows (not random batches).
- **M1.5:** **HellaSwag was blocked.** `github.com/rowanz/hellaswag` returns 404; the GitHub API maps it to a **wikiHow DMCA
  takedown (github/dmca 2026-09-14)**. A Hugging Face mirror (`Rowan/hellaswag`) still exists, but it's the same contested
  content, so it was **not downloaded**.
- **M1.5 (2026-11-18, user decision):** HellaSwag **replaced by ARC-Easy (CC BY-SA 4.0) + LAMBADA (CC BY 4.0, OpenAI's
  preprocessed test set)**; HellaSwag code removed. Both load through `datasets` (<2 MB). Prompt/scoring follow
  lm-evaluation-harness (`Question: ... Answer:` + choice; LAMBADA = greedy exact match of the last word), so numbers
  are comparable to published ones. acc_norm normalizes per token (harness: per character). One shared scorer
  (`score_continuations`) crops contexts longer than the model's block size from the left.
- **Phase 2 (2026-11-18):** our own 124M base isn't trained yet (user's GPU run), so SFT/DPO are developed and
  demonstrated on **OpenAI's GPT-2 124M weights** as a stand-in base (same architecture, loads into our `GPT`). The code
  takes any base (`--init_from=gpt2` or a checkpoint path); rerun the same commands on our own 124M once it exists.
  CPU speed for 124M: ~335 train tok/s, ~1,060 forward tok/s, so CPU runs are short demos; full runs belong on a GPU.
- **M2.1:** Chat tokens use the first free IDs after GPT-2's vocab. Our own models already have those rows (vocab padded
  to 50,304); GPT-2's embedding is grown to 50,260. Message text is encoded with `encode_ordinary` (typed special-token
  strings stay text). The `<|assistant|>` role token is masked (we supply it at inference); the `<|end|>` after each
  reply is trained (the model must learn to stop).
- **M2.2:** SFT data = Dolly-15k (human-written, CC BY-SA 3.0) over Alpaca (model-generated) or smoltalk (model-generated).
  Prep writes readable `{"messages": [...]}` jsonl; `sft.py` tokenizes at load (14k conversations: < 1 s). Batches are padded
  to the longest conversation in the batch; on CPU use `--batch_size=1` with gradient accumulation (no padding waste).
  No resume for SFT/DPO (each run is < 1 GPU-hour). Eval = masked val loss + answers to 4 fixed prompts with the fraction
  that end with `<|end|>`; the 50-prompt held-out check is `scripts/eval_chat.py` (numbers in experiments.md).
- **M2.3:** DPO data = UltraFeedback binarized (the plan's suggestion), only the two preference parquet files downloaded
  (~233 MB, not the full ~650 MB repo). Policy and reference are two copies of the SFT model; reference log-probs are
  computed per batch (no precomputed cache). Chosen and rejected go through the model in one stacked batch. Eval =
  DPO loss, reward accuracy and margin on held-out pairs + the SFT sample prompts.
- **M2.3:** The CPU run was **stopped at step 50 and resumed on request**, which added `--resume=True` to `dpo.py`
  (checkpoint now holds optimizer state + data order/position; resume == uninterrupted run, bit-identical, tested).
- **M2.4:** `gradio==6.32.0` added (plan-specified). The demo binds to 127.0.0.1 only, no public share link, Gradio
  analytics off. No KV cache yet: each new token re-reads the whole conversation (~10 s per short answer on CPU).
  KV cache + streaming belong to Phase 4 (deploy). Colab notebook gained Part C (SFT + DPO on the GPU + SFT-vs-DPO samples).
- **2026-11-18, GPU route (user decision): free Kaggle/Colab.** Added `notebooks/kaggle_train.ipynb` (2× T4 DDP,
  2.5B tokens over ~2 sessions; data + checkpoint carried between sessions as the notebook's output, since Kaggle has no
  Drive) and `max_hours` in `train.py` (save + stop cleanly before Kaggle's 12 h limit; rank 0 decides and broadcasts so
  DDP ranks stop on the same step; tested incl. the 2-process path). Code reaches Kaggle/Colab as a zip instead of a
  GitHub clone. SFT/DPO now skip examples longer than the model's context (they would have crashed on a base model
  with block_size < 1024). All notebook commands dry-run on CPU with a tiny model (stop/resume, SFT, DPO, eval, sample);
  the GPU-only parts (CUDA, fp16 on T4, `torch.compile`, NCCL) are still untested until the first Kaggle/Colab run.
- **2026-11-18, Kaggle via CLI (user's choice):** code uploaded as a private dataset, notebook pushed with
  `kaggle kernels push --accelerator NvidiaTeslaT4` (= GPU T4 x2). The first account's runs got no GPU and no internet
  (CPU image) despite correct settings and phone verification, so the user switched to a second Kaggle account, where it
  worked immediately. **Session 1 is running there:** torch 2.11 + CUDA 13.0, 2× Tesla T4; GPU smoke test passed
  (DDP on 2 GPUs, fp16 + GradScaler, `torch.compile`): the first time the GPU code path ran on real GPUs.
  Details and CLI gotchas: `docs/kaggle.md`.
- **2026-11-19, session 1 lost (~11.5 GPU-h):** still running at Kaggle's 12 h limit, so Kaggle cancelled it, and a
  cancelled run keeps **no output** (no checkpoint, no logs). Training was set to stop at 11 h. The live log stopped at
  ~1 MB, during data prep, so the cause isn't confirmed. A local 2-process DDP run with an exhausted `max_hours`
  stops, saves and exits in 13 s, so the stop path itself works. Most likely: saving the 6.5 GB output (5 GB of shards
  + checkpoint) after the notebook ended didn't fit in the last hour. **Fix:** data now goes to `/tmp` and is
  re-prepared each session (~15 min), so the output is only the ~1.5 GB checkpoint. Training stops at 10 h (2 h
  margin). Data-prep progress bars go to a file, so the live log shows training (speed, the stop). Restarted
  2026-11-19 06:22 (version 2): GPUs, internet and the smoke test OK; `/tmp` has 2.5 TB free.
- **2026-11-19/20, sessions 1–2c:** session 1 stopped itself at step 2,406 (val 3.543). Session 2 spent ~4 GPU-h on
  nothing: `prepare_fineweb.py` wrote the data, then hung at exit on an in-flight download. The same hang lost the first
  data notebook's output. Fixed with a hard exit and a 1 h prep timeout (872a95e). The leftover quota then went to two
  short sessions, to **step 3,098 (65%), val 3.454**. The data now comes from a CPU-only notebook, so later sessions
  skip the prep. Session 3 (Sat 05:35, ~7.2 h) finishes pretraining.
- **2026-11-21, session 3 (M1.3 done):** 3,098 → 4,768 in 7.6 h, **final val 3.351**. The notebook's eval: ARC-Easy
  0.470 (GPT-2 0.444), LAMBADA 0.190 (GPT-2 0.309), val 3.309 (GPT-2 3.277). That eval ran in emulated bf16 on the T4,
  which shifted GPT-2's scores but barely ours; `eval.py` now uses fp16 there. The fp32 CPU re-check: val 3.308
  (GPT-2 3.264), ARC-Easy 0.472 (0.438), LAMBADA 0.193 (0.326). A watcher pushed the Phase 2 session (SFT + DPO on this checkpoint) as soon as the step-4,768 eval was in.
- **2026-11-21, Phase 2 on our own base (E2.4):** full SFT (900 steps, held-out loss 3.300 → 2.909) and DPO
  (500 steps, held-out reward accuracy 67%, margin +0.58) in one ~1.5 h Kaggle session. Samples: right chat format,
  124M-level content; DPO made 2 of 4 sample answers loopier. The notebook's final demo cell failed on an import
  (`pip install -e` isn't seen by the running kernel), after both checkpoints were saved; fixed. GPU quota left this
  week: 20.7 h (resets 2026-11-28 05:30 local).

- **2026-11-21, scale-up plan (user decision):** instead of Phase 3 now, grow the model step by step: 253M → 537M
  → 1.02B, each Chinchilla-sized (20 tokens/param: 5.1B / 10.7B / 20.3B tokens) on FineWeb-Edu text no smaller model
  saw, same val text for all. Free 2× T4 time: ~87 h / ~386 h / ~1,345 h; 500M and 1B likely need a rented GPU
  (decide after 250M). Phase 3 moves to the end, on the biggest model. Kaggle: our account plus a teammate's, taking
  turns on one run. `kaggle_train_124m.ipynb` became `kaggle_train.ipynb` (model chosen by `NAME`).

- **2026-11-24, S1 253M at step 5,606 / 9,650 (E3.1):** five ~10 h sessions across both accounts (Sat–Tue), val
  3.704 → 3.408 → 3.286 → 3.204 → **3.154**; beat OpenAI's GPT-2 124M (3.264) at ~2.0B tokens. Both accounts are out
  of GPU time until Sat 28 Nov 05:30; ~4 more sessions (~35 h) after that.

- **2026-11-29, S1 at step 7,666 / 9,650 + reference models (E3.0):** sessions 6–7 (one Kaggle-wide queue
  stall of 5 h 15 m), val **3.078**. `eval.py` now runs any Hugging Face model (`hf:<repo>`); 8 public 125M–410M
  models scored on our benchmarks. The 253M already beats GPT-2 124M and GPT-Neo 125M on val; GPT-2 medium
  (2.987) is next. SmolLM leads ARC-Easy by far (0.70 at 360M, 600B tokens of similar text).

- **2026-11-30, S1 253M done (E3.1):** 9 sessions, step 9,650 (5.06B tokens). Final eval val **3.005** (GPT-2
  medium 2.987, our 124M 3.308), ARC-Easy **0.535** (beats GPT-2 medium 0.491 and Pythia 410M 0.519), LAMBADA
  0.257 (still our weak spot: fiction). Next: the 500M/1B compute decision (free 2× T4 ≈ 386 h for 537M; a
  rented GPU needs the user's OK), then Phase 3 on the biggest model.

- **2026-12-01, LAMBADA anneal on the 253M (E3.2):** `train.py --init_from` continues pretraining from a checkpoint
  (fresh optimizer and lr schedule; tested). 400 steps (210M tokens) at lr 1e-4 → 1e-5, two arms in parallel:
  fiction (half FineWeb-Edu, a quarter each PG-19 books and Cosmopedia stories) raised LAMBADA **0.257 → 0.274**
  (ppl 98.5 → 73.9) at a cost of val +0.026 and ARC-Easy −0.016; the FineWeb-Edu-only control got 0.266 (ppl 95.8)
  with almost no cost. So about half the gain is the anneal itself, half the fiction.

- **2026-12-01, second fiction anneal (E3.3):** 800 more steps (419M tokens, ~75% books and stories none of the
  runs had seen) from E3.2's fiction model: LAMBADA **0.281** (ppl 67.7), ARC-Easy 0.531 / acc_norm 0.472 (best yet),
  val 3.058 (+0.053 vs the 253M). Diminishing returns: +0.007 for 2× the tokens of E3.2's +0.017. Our Kaggle GPU
  quota is ~2 h until the Sat 5 Dec reset.

- **2026-12-02, WSD schedule test (E3.4):** `train.py --wsd_decay_iters` (warmup-stable-decay; tested) lets a long
  run end in any week. Test on the teammate's account, the 253M with E3.2's control data: lr 3e-4 held flat, then a
  100-step decay → val 3.069 (+0.064), ARC-Easy 0.518, LAMBADA 0.252, worse than the 253M on every metric; val was
  still rising when the decay began. Partly a test artifact (a 200M-token pool read about once, which the model fit).
  **Next run: continue the 253M** (chosen over the 537M: same GPU-hours and predicted loss, but it builds on the
  model we have and can stop in any week): ~85% FineWeb-Edu it never saw + ~15% books and stories, mixed inside the
  shards and read in order; WSD at stable lr **2e-4** (lowered from 3e-4 after this test), decay over the last
  ~10–15% of the steps. Starts after the Sat 5 Dec quota reset; data prep (CPU) before then.

- **2026-12-02, data for the 253M's continuation (E3.5):** `prepare_fineweb.py --mix` (tested) interleaves datasets
  by token share inside the shards. 23.5B tokens in 3 parts (Kaggle CPU notebooks, 40–80 min each, identical on both
  accounts): 85% FineWeb-Edu crawl CC-MAIN-2023-50 (not `sample-100BT`, which contains `sample-10BT`), 7.5% each PG-19
  and Cosmopedia stories (after E3.2/E3.3's), val documents kept out. `configs/cont_250m.yaml` (44,800 steps, WSD
  2e-4, decay over the last 6,000) and `kaggle_train.ipynb` start the first session from the 253M after the
  Sat 5 Dec quota reset.

- **2026-12-05 → 22, E3.5 sessions 1–20:** a script (`chain_cont.py`, kept local: it holds account details) chains the
  sessions across both Kaggle accounts: it pushes the next session when one ends, if the other account has at least
  2 h of quota left. 20 sessions in three quota weeks reached **step 20,158 / 44,800**. Val rose to 3.1365 by step
  1,600 (the re-warm cost E3.4 predicted), then fell steadily; it dropped back below its step-0 value (3.0465) for
  good around step 15,900, in week 3 rather than week 1 as hoped. It kept falling, so the lr stayed at 2e-4. Speed
  varies by Kaggle machine: 27.5–33.3 s/step. Several handoffs were late because the laptop running the chain was
  asleep. Next sessions start after the Sat 26 Dec quota reset. Session table in experiments.md (E3.5).

- **2026-12-23, GitHub:** the repo is published as `mini-llm-from-scratch` (private for now). Before the first push,
  commit e-mails were switched to the GitHub no-reply address (backup bundle kept locally); the code is
  unchanged.

## Open issues
- PyYAML parses `6e-4` as a string — write floats in YAML as `6.0e-4` (documented in `load_config`).
- ~~char model GPU run~~ done (E0.5b). ~~124M run~~ done (E1.3b). ~~Phase 2 on our own base~~ done (E2.4); Colab Part A for the char model
  (M0.5 target val < 1.6). Kaggle and Colab still get the code as `minillm_code.zip` (`git archive`).
