# Experiments

Every training run worth remembering: config, result, notes. Newest at the bottom of each section.

## Phase 0 — Shakespeare (character-level)

### E0.3 — Bigram baseline (M0.3)
- **Command:** `python -m minillm.bigram` (defaults: batch 32, block 8, AdamW lr 1e-2, 3000 iters, seed 1337)
- **Hardware:** laptop CPU, ~10 s total.
- **Params:** 4,225 (65×65 table).

| step | train loss | val loss |
|---:|---:|---:|
| 0 | 4.1744 | 4.1744 |
| 500 | 2.5343 | 2.5573 |
| 1000 | 2.4834 | 2.5161 |
| 2000 | 2.4634 | 2.4899 |
| 3000 | 2.4657 | **2.4894** |

- **Sample (300 chars):**
  ```
  Footy t busacllfllo kinghourat qu ledes3x hie velerkearthe I y
  NARICArey me fr'd nd, soth pth t y lige s tencoulf ad ded,
  ARD ea ad hean, tagrso, d LEEno ge at ver;
  ```
- **Notes:** Starts at exactly ln(65) = 4.1744 thanks to zero init. Plateaus at ~2.49 — the floor for one
  character of context. Letter-pair structure (spaces, capitalized speaker names, line breaks) is visible.
  **Baseline to beat: val 2.49.**

### E0.5a — Tiny char GPT on CPU (M0.5)
- **Command:** `python -m minillm.train configs/tiny_test.yaml`
- **Model:** 4 layers, 4 heads, d=128, context 64 → **809,856 params**. Batch 12, AdamW lr 1e-3 → 1e-4 cosine,
  warmup 100, 2000 iters (1.5M tokens), fp32, seed 1337.
- **Hardware:** laptop CPU (10 threads), **92 s** total, ~19–50k tokens/s.

| step | train | val |
|---:|---:|---:|
| 0 | 4.1702 | 4.1677 |
| 250 | 2.4375 | 2.4471 |
| 500 | 2.2748 | 2.2916 |
| 1000 | 1.9854 | 2.0389 |
| 1500 | 1.8476 | 1.9557 |
| 2000 | 1.7657 | **1.9188** |

- **Sample** (`python -m minillm.sample --ckpt=checkpoints/tiny_test/ckpt.pt --prompt=ROMEO: --temperature=0.7`):
  ```
  ROMEO:
  As priral not up that all that distering and this
  and to thou didle det shall son kind all why it
  The dear dath dusight, if do bed heard hard,
  Our in gretterforeng lood here his surven,
  ```
- **Notes:** Beats the bigram (2.49) by 0.57 nats with 3 min of CPU. It has learned verse-like line lengths,
  capitalized line starts, real short words and plausible pseudo-words. The train/val gap is small (0.15), so it's
  still underfitting; a bigger model or longer training would help. That's what `char_shakespeare.yaml` does on a GPU.

## Phase 1 — FineWeb-Edu (GPT-2 BPE)

### E1.3a — CPU smoke run of the 124M pipeline (M1.3)
- **Command:** `python -m minillm.train configs/gpt2_124m.yaml --n_layer=4 --n_head=4 --n_embd=128 --block_size=256
  --batch_size=8 --grad_accum_steps=1 --max_iters=300 --lr_decay_iters=300 --warmup_iters=20 --lr=2.0e-3 --compile=False ...`
- Same config file, data (FineWeb-Edu mini), tokenizer (GPT-2, vocab 50304), sequential loader as the real run; tiny model:
  **7.27M params** (6.4M of them the tied embedding). 300 steps × 2,048 tokens = 0.6M tokens. CPU: **~2.2k tok/s**, 4.7 min.

| step | train | val |
|---:|---:|---:|
| 0 | 10.8510 | 10.8527 (= ln 50304) |
| 150 | 7.5543 | 7.5450 |
| 300 | 7.3544 | **7.3434** |

- **Samples:** step 0 = uniformly random tokens (`followed Kou infusedQuotesgy recharge …`). Step 300 = frequent English
  words in plausible-ish order (`… the most of one to this a time have be made will are have a the country.`). That's
  the expected "unigram/bigram stage" of a language model.
- **Takeaway:** pipeline correct end to end. The real run needs a GPU: at 2.2k tok/s, 2.5B tokens would take ~13 years on this CPU.

### E1.3b — GPT-2 124M on GPU (Kaggle, 2× T4) — ✅ val 3.351 at 2.5B tokens (target ≈ 3.5)
- `notebooks/kaggle_train.ipynb`: 2.5B FineWeb-Edu tokens = 4,768 steps of 524,288 tokens, GPT-2 architecture,
  fp16 + GradScaler, `torch.compile`, DDP on 2 T4s (micro 8×1024, accum 32 per GPU), lr 6e-4, warmup 178 steps.
- Target: val ≈ 3.5 at 2.5B tokens (≈ 3.3 needs the 10B run); OpenAI's GPT-2 124M scores 3.2643 on our val split.
- **Speed:** 35,700–36,600 tok/s (14.3–14.7 s/step), MFU 23.5–24.1%.
- **Session 1** (2026-11-19, second attempt; the first was lost at Kaggle's 12 h limit, see PROGRESS): 9.75 h of training,
  stopped itself at step 2,406 (50.5%, 1.26B tokens) with the checkpoint saved.

| step | tokens | train | val |
|---:|---:|---:|---:|
| 0 | 0 | 11.009 | 11.009 |
| 250 | 131M | 5.622 | 5.688 |
| 500 | 262M | 4.684 | 4.785 |
| 1000 | 524M | 3.890 | 3.989 |
| 1500 | 786M | 3.641 | 3.740 |
| 2000 | 1.05B | 3.510 | 3.610 |
| 2406 | 1.26B | 3.438 | 3.543 |
| 2500 | 1.31B | 3.421 | 3.525 |
| 2750 | 1.44B | 3.384 | 3.490 |
| 2970 | 1.56B | 3.362 | 3.471 |
| 3000 | 1.57B | 3.352 | 3.460 |
| 3098 | 1.62B | 3.347 | 3.454 |
| 3250 | 1.70B | 3.328 | 3.439 |
| 3500 | 1.84B | 3.305 | 3.412 |
| 3750 | 1.97B | 3.290 | 3.397 |
| 4000 | 2.10B | 3.270 | 3.381 |
| 4250 | 2.23B | 3.259 | 3.367 |
| 4500 | 2.36B | 3.247 | 3.359 |
| 4750 | 2.49B | 3.240 | 3.353 |
| 4768 | 2.50B | 3.240 | **3.351** |

- **Session 2** (2026-11-19 20:46) trained nothing: the data prep wrote all shards, then the process never exited
  (see `docs/kaggle.md`). Stopped by hand at 00:43 after ~4 GPU-h.
- **Sessions 2b and 2c** (2026-11-20, the week's leftover quota): 2,406 → 2,970 (2.45 h of training, data prepared in
  `/tmp`), then 2,970 → 3,098 (0.57 h, data mounted from `kaggle_prepare_data.ipynb`). Each loaded the previous
  checkpoint and continued the loss curve without a jump. Speed 33,600–34,100 tok/s (15.4–15.6 s/step), a little
  below session 1. A 0.5 h session in between skipped training: the notebook needs at least 0.5 h of budget.
- **Session 3** (2026-11-21, after the quota reset): 3,098 → 4,768 in 7.6 h (16.1–16.3 s/step, ~32.5k tok/s, MFU
  ~21.5%). Pretraining total: 20.3 h of training over four sessions, plus ~4 GPU-h lost in session 2.
- **Final: val 3.351 (train 3.240) after 4,768 steps = 2.50B tokens.** The ≈ 3.5 target was passed around step 2,500.
  A power law fitted to steps 1,000–4,250 forecast 3.339; the curve flattened a bit more at the end of the cosine.
- **Benchmarks** (`minillm.eval` at the end of the notebook, both models in the same run: Kaggle T4, autocast,
  first 262,144 val tokens, full ARC-Easy and LAMBADA test sets):

| model | val loss | perplexity | ARC-Easy acc | acc_norm | LAMBADA acc | LAMBADA ppl |
|---|---:|---:|---:|---:|---:|---:|
| OpenAI GPT-2 124M | 3.2773 | 26.5 | 0.4436 | 0.3868 | 0.3093 | 38.8 |
| ours, E1.3b (2.5B FineWeb-Edu tokens) | 3.3085 | 27.3 | **0.4701** | **0.4078** | 0.1902 | 320.3 |

- **fp32 re-check on the laptop CPU** (`python -m minillm.eval --models <ckpt> --device cpu`, same val text: the
  local val split is the stream's first 5M tokens, inside the 10M Kaggle held out), next to GPT-2's fp32 numbers
  from E1.5:

| model (fp32, CPU) | val loss | perplexity | ARC-Easy acc | acc_norm | LAMBADA acc | LAMBADA ppl |
|---|---:|---:|---:|---:|---:|---:|
| OpenAI GPT-2 124M (E1.5) | **3.2643** | 26.2 | 0.4381 | 0.3817 | **0.3256** | **40.1** |
| ours, E1.3b | 3.3083 | 27.3 | **0.4722** | **0.4082** | 0.1929 | 320.0 |

- Against the E1.5 bars (fp32): **ARC-Easy ≥ 0.44 met**, +0.034 over GPT-2 (one score's standard error is ±0.010).
  **Val ≤ 3.26 missed**: 0.044 behind GPT-2 on this text. **LAMBADA ≥ 0.33 missed by far** (0.19, ppl 320 vs 40).
  LAMBADA asks for the last word of a novel's passage; FineWeb-Edu is filtered for educational pages and holds
  little fiction, which is the likely reason. E1.5 expected it to be harder, not this much harder.
- The 3.3085 here and the 3.351 in the training log measure different val text (first 262,144 tokens vs the fixed
  random batches of `estimate_loss`).
- **Precision:** the notebook's eval ran in bf16, which the T4 only emulates. It barely changed our model (val
  3.3085 vs 3.3083 in fp32, ARC 0.4701 vs 0.4722, LAMBADA 0.1902 vs 0.1929) but did move GPT-2 (val 3.2643 → 3.2773,
  LAMBADA 0.3256 → 0.3093), so the T4 table understates GPT-2's lead; use the fp32 table. A likely cause is GPT-2's
  few huge activation dimensions, which lose precision at bf16's 8-bit mantissa; not verified. `eval.py` now uses
  fp16 on T4s, like training.
- **Samples** (prompt "The most important thing to understand about photosynthesis is that"): fluent, on-topic
  sentences with wrong facts and loops: "the conversion of the molecule of carbon dioxide (CO2) to carbon dioxide
  (CO2)", "a process that is not chemical, but rather an energy source that is not energy". Normal for a 124M base
  model; the step-4,768 training sample reads the same way.

### E1.4 — Architecture ablations (M1.4)
- **Command:** `python scripts/run_ablations.py` (config `configs/ablation.yaml`; results in `checkpoints/ablation/results.json`).
- **Setup:** char-level Shakespeare (CPU-feasible; the FineWeb setup runs at ~2.2k tok/s on this CPU). 4 layers, 4 heads,
  d=128, context 128, ~0.8M params, batch 12, 2000 steps (3.1M tokens), AdamW 1e-3 → 1e-4 cosine, no dropout.
  **One change at a time** vs the GPT-2 baseline, **3 seeds** each. Same seed ⇒ identical training batches across
  variants, and val is scored on the same 100 fixed batches (~154k tokens), so deltas are *paired* per seed.

| variant | params | val loss (mean ± std, 3 seeds) | **Δ val vs baseline** (paired mean ± std) | per-seed Δ |
|---|---:|---:|---:|---|
| baseline (GPT-2: learned pos, LayerNorm, GELU) | 818,048 | 1.8347 ± 0.0097 | — | — |
| + RoPE | 801,664 | 1.6720 ± 0.0009 | **−0.1628 ± 0.0088** | −0.172 −0.154 −0.162 |
| + RMSNorm | 816,896 | 1.8340 ± 0.0114 | −0.0008 ± 0.0072 | −0.005 −0.005 +0.008 |
| + SwiGLU (param-matched) | 822,848 | 1.7368 ± 0.0277 | **−0.0980 ± 0.0194** | −0.088 −0.120 −0.085 |
| + QK-norm | 818,560 | 1.7700 ± 0.0126 | **−0.0648 ± 0.0158** | −0.068 −0.048 −0.079 |
| + GQA (2 of 4 k/v heads) | 752,000 | 1.8508 ± 0.0074 | +0.0161 ± 0.0129 | +0.001 +0.022 +0.025 |
| **RoPE + RMSNorm + SwiGLU (Llama-style)** | 805,312 | **1.5762 ± 0.0143** | **−0.2586 ± 0.0118** | −0.254 −0.250 −0.272 |

(Wall-clock per run ranged 3–10 min; early runs shared the CPU with other jobs, so timings are not a speed comparison.)

**Conclusions**
- **RoPE: big, rock-solid win** (−0.16, same sign and size on every seed). Learned position vectors have to be learned
  one by one from data; at this small budget that's expensive, while RoPE provides relative position for free. Expect a
  smaller (but still positive) gap at 124M/10B tokens, where learned embeddings get plenty of data.
- **SwiGLU: clear win** (−0.10) at equal parameter count. The gating is simply a better MLP.
- **RMSNorm: no measurable difference** (−0.001 ± 0.007, inside seed noise). As expected: its benefit is simplicity
  and speed, not loss. Adopt it because it's cheaper, not because it's better.
- **QK-norm: a real win here** (−0.065). Normalized q/k keep attention logits in a well-behaved range at lr 1e-3. Its
  known benefit at scale is stability (no loss spikes); this small-scale gain may partly be an LR interaction. Worth
  re-checking at 124M before relying on it.
- **GQA: small cost** (+0.016, with 8% fewer params). That's expected: GQA trades a little quality for a 2× smaller KV
  cache at inference. Use it for serving efficiency, not quality.
- **The gains stack almost additively:** RoPE + RMSNorm + SwiGLU = −0.259 vs the sum of individual effects −0.262.

**Recommendation for our own 124M GPU run:** train the Llama-style variant
(`--pos_emb=rope --norm=rmsnorm --mlp=swiglu`, optionally `--qk_norm=True`). Same hyperparameters work. Keep the plain
GPT-2 architecture only if we want a like-for-like comparison against OpenAI's GPT-2 (whose weights only load into the
default architecture). Caveat: these are 0.8M-param, char-level, 3M-token results; effect sizes at 124M will differ.

### E1.5 — Evaluation (M1.5)
- **Command:** `python -m minillm.eval --models gpt2 checkpoints/fineweb_cpu_smoke/ckpt.pt` (CPU, ~20 min for both)
- Val = first 262,144 tokens of our FineWeb-Edu val shard, non-overlapping windows of each model's context.
  ARC-Easy = full test set (2,376), LAMBADA = full OpenAI test set (5,153), zero-shot.

| model | params | context | FineWeb-Edu val loss | perplexity | ARC-Easy acc | ARC-Easy acc_norm | LAMBADA acc | LAMBADA ppl |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OpenAI GPT-2 124M weights, **running in our `model.py`** | 124,439,808 | 1024 | **3.2643** | 26.2 | **0.4381** | 0.3817 | **0.3256** | **40.1** |
| ours: CPU smoke (E1.3a, 0.6M training tokens) | 7,265,024 | 256 | 7.3431 | 1545.4 | 0.2694 | 0.2820 | 0.0000 | 1.7M |
| ours: GPT-2 124M (E1.3b, 2.5B FineWeb-Edu tokens) | 124,475,904 | 1024 | 3.3083 | 27.3 | **0.4722** | **0.4082** | 0.1929 | 320.0 |
| *random guessing* | | | | | ~0.25 | ~0.25 | 0 | |

- **Scorer check:** GPT-2's ARC-Easy acc (0.4381), LAMBADA acc (0.3256) and ppl (40.05) **match EleutherAI's
  lm-evaluation-harness numbers for `gpt2`** (0.4381 / 0.3256 / 40.06). Our scoring code reproduces the standard
  setup. acc_norm differs on purpose: we normalize by token count, the harness by character count (it reports ~0.39).
- **Model-correctness check** (`tests/test_eval.py`): OpenAI's GPT-2 weights in our code vs Hugging Face's GPT2LMHeadModel
  on 4×1024 random tokens. **Max |logit diff| 2.37e-4** (mean 8.2e-6; logit std 6.8), **argmax identical at 100%** of
  positions. Parameter count identical (124,439,808). `model.py` is a faithful GPT-2.
- The smoke model is at chance on ARC-Easy (0.27, within noise of ~0.25 at n=2,376) and never gets a LAMBADA word.
  That's expected after 0.6M tokens. These are the numbers the real 124M run has to move.
- **Bars for our 124M run:** val ≤ 3.26, ARC-Easy acc ≥ 0.44, LAMBADA acc ≥ 0.33. GPT-2 was trained on WebText, not
  FineWeb-Edu, so a FineWeb-Edu model should beat it on val loss and (being education-heavy) likely on ARC-Easy; LAMBADA
  (fiction) may be harder for it.
- **HellaSwag (the plan's benchmark) replaced** by ARC-Easy + LAMBADA after its source was taken down by a DMCA notice
  (user decision, see `docs/data_cards.md`).

### E0.5b — 10.7M char GPT on a GPU (M0.5) — ✅ val 1.4689 (target < 1.6)
- **Where:** Kaggle, 1× Tesla T4, fp16 + GradScaler, `torch.compile`, via `notebooks/kaggle_char_shakespeare.ipynb`
  (pushed with the Kaggle CLI, `docs/kaggle.md`). `configs/char_shakespeare.yaml`: 6 layers, 6 heads, d=384, context 256,
  dropout 0.2, 10,770,816 params, batch 64 × 256 = 16,384 tokens/step, AdamW 1e-3 → 1e-4 cosine.
- **First real-GPU run of our code.** ~143k tok/s on one T4 (MFU ~15.7%: a 10M model is too small to keep a GPU busy).

**Run 1: 5,000 steps** (the original config, nanoGPT's budget). Val bottoms out, then the model memorizes:

| step | 500 | 1000 | 1500 | **2000** | 2500 | 3000 | 4000 | 5000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 1.5179 | 1.2701 | 1.1447 | 1.0466 | 0.9489 | 0.8496 | 0.6825 | 0.5932 |
| val | 1.7102 | 1.5328 | 1.4813 | **1.4798** | 1.5035 | 1.5529 | 1.6556 | 1.7332 |

10.7M parameters vs 1M characters of training text: after ~2,000 steps (~33M tokens, ~33 epochs) the train/val gap
explodes. `train.py` keeps the *latest* checkpoint, so the saved model was the overfit one (val 1.73).

**Run 2: 2,000 steps** (config changed to `max_iters: 2000`, cosine ends where val is best), **6.6 min**:

| step | 0 | 250 | 500 | 750 | 1000 | 1250 | 1500 | 1750 | 2000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 4.3161 | 1.9570 | 1.5321 | 1.3577 | 1.2609 | 1.1902 | 1.1318 | 1.0927 | 1.0684 |
| val | 4.3147 | 2.0693 | 1.7217 | 1.5712 | 1.5246 | 1.4891 | 1.4746 | 1.4692 | **1.4689** |

- **Val 1.4689 at the end, target < 1.6 met.** nanoGPT's published best for this exact model is 1.4697: same result.
  Finishing the LR schedule at 2,000 steps beats run 1's best (1.4798, reached mid-schedule at a still-high LR).
- **Sample** (`--prompt=ROMEO: --temperature=0.8`):
  ```
  ROMEO:
  All that I will beat a sail of mine eyes,
  Unless her triumphant her brother use to the friends
  Hath sworn my father, and I meet thee to thy heart
  On thy liberty in the neck. Thou mayst very good
  ...
  HENRY BOLINGBROKE:
  Saddle me so, for this not I am near to thee.

  DUKE OF YORK:
  And I must resolve the duke.

  DUCHESS OF YORK:
  But when I am so strange?
  ```
  Real verse rhythm, archaic forms ("Hath", "thee", "Thou mayst"), real character names from the history plays, and
  mostly real words; the meaning drifts within a line or two. Compare the bigram (2.49) and tiny CPU model (1.92).

## Phase 2 — Chat model (SFT + DPO)

Base for the laptop demos (E2.2, E2.3): **OpenAI's GPT-2 124M weights** in our `GPT` class. E2.4 runs the full
configs on **our own 124M** (E1.3b) on Kaggle.

### E2.2 — SFT of GPT-2 124M on Dolly-15k, CPU demo (M2.2)
- **Command:** `python -m minillm.sft configs/sft.yaml --out_dir=checkpoints/sft_gpt2_cpu --batch_size=1
  --grad_accum_steps=8 --max_len=512 --max_iters=300 --lr_decay_iters=300 --warmup_iters=20 --eval_interval=100
  --eval_examples=100 --sample_len=96`
- 300 steps × 8 conversations = 2,400 conversations (**0.18 epochs** of the 13,687 that fit in 512 tokens; 828 longer
  ones skipped). AdamW lr 1e-4 → 1e-5 cosine, fp32, laptop CPU, **36 min** (~180 tok/s incl. padding).

| step | train loss (masked) | held-out val loss (100 convs) | turns ended with `<|end|>` (4 fixed prompts) |
|---:|---:|---:|---:|
| 0 (base GPT-2 + new chat tokens) | | 2.9456 | 0% |
| 100 | 2.7449 | 2.7408 | 25% |
| 200 | 2.4045 | 2.6538 | 75% |
| 300 | 2.2482 | **2.6256** | 75% |

**Held-out instructions** (first 50 val prompts, never trained on; temperature 0.7, max 128 tokens, seed 0):

| model | ended its turn with `<|end|>` | echoes the prompt back | answer length (median / mean tokens) |
|---|---:|---:|---:|
| base GPT-2 (+ chat tokens) | 0% | 24% | 128 / 128 (always hits the limit) |
| **after SFT** | **82%** | **0%** | **21 / 45** |

**Samples** (same prompts and seed, before → after):

| prompt | base GPT-2 | after SFT (step 300) |
|---|---|---|
| What is the capital of France? | `What is the capital of France?§§§§§§§§…` (no end) | `Paris` |
| Give me three tips for staying healthy. | a recipe blog post about pepper sauce (no end) | `1. Exercise! Exercise helps you to lose weight. Exercise helps to keep you fit. …` (repeats, no end) |
| Explain what a computer is to a five-year-old. | repeats the question, then a forum post (no end) | `Computer is a computer, a high-performance computing system, … designed to run many programming languages such as Python, Ruby, C#, and Java.` |
| Write a short poem about the ocean. | `It is a great thing. It is a great thing. …` (no end) | `Write a short poem about the ocean.` (echo: a remaining failure mode) |
| Classify each of the following as an instrument or tool: … (held-out) | legal text about "s. 7.10 (3)" (no end) | `The instrument is a tool designed to drill holes …` (right format, wrong answer) |

- **Takeaway (M2.2 acceptance: met):** after 0.18 epochs on a CPU the model answers *in the assistant format*: it
  replies instead of continuing the document, stays on topic, gives short answers, and ends its turn 82% of the time
  (0% before). *Content* is weak (wrong classifications, repetition, one echo), as the plan expects at 124M,
  especially with 2,400 examples. A full GPU run (`configs/sft.yaml`: ~2 epochs) should cut repetition further.
- In the local demo (M2.4): "What is the capital of Italy?" → "The capital of Italy is Rome, but it is not a capital."

### E2.3 — DPO on UltraFeedback, starting from E2.2's SFT model, CPU demo (M2.3)
- **Command:** `python -m minillm.dpo configs/dpo.yaml --init_from=checkpoints/sft_gpt2_cpu/ckpt.pt
  --out_dir=checkpoints/dpo_gpt2_cpu --batch_size=2 --grad_accum_steps=2 --max_iters=100 --lr=1.0e-5 --min_lr=1.0e-6
  --warmup_iters=10 --lr_decay_iters=100 --eval_interval=50 --eval_pairs=100 --sample_len=96`
- 100 steps × 4 pairs = **400 preference pairs** (1.4% of the 29,505 that fit in 512 tokens). beta 0.1, AdamW lr 1e-5 →
  1e-6 cosine, fp32, laptop CPU. Policy and frozen reference both start from the SFT model.
- **Stopped at step 50 and resumed** (user request). The step-50 checkpoint predates resume support, so AdamW's moment
  estimates restarted from zero at step 50 (data order and LR schedule continued exactly). Resume is now exact and tested.
- Speed: 45 s/step before the stop, 18 s/step after resuming (same settings; probably other load on the machine
  during the first half, cause not pinned down). ~52 min of training in total.

**Held-out preference pairs** (100 pairs from UltraFeedback test_prefs, never trained on):

| step | val DPO loss | reward accuracy (chosen scored higher) | reward margin (mean r_w − r_l) |
|---:|---:|---:|---:|
| 0 (= SFT model) | 0.6931 (= ln 2) | n/a (policy = reference: every pair ties at 0) | +0.0000 |
| 50 | 0.6227 | 65.0% | +0.2530 |
| 100 | **0.6140** | **63.0%** | **+0.3019** |

**Held-out instructions** (`python scripts/eval_chat.py gpt2 checkpoints/sft_gpt2_cpu/ckpt.pt
checkpoints/dpo_gpt2_cpu/ckpt.pt`: first 50 Dolly val prompts, temperature 0.7, max 128 tokens, seed 0):

| model | ended its turn with `<|end|>` | echoes the prompt back | answer length (median / mean tokens) |
|---|---:|---:|---:|
| base GPT-2 (+ chat tokens) | 0% | 24% | 128 / 128 |
| SFT (E2.2) | **82%** | 0% | 21 / 45 |
| SFT + DPO (E2.3) | 74% | 0% | **40 / 57** |

DPO roughly **doubled the median answer length** and slightly lowered how often the model ends its turn on its own (more
answers hit the 128-token cap). That's DPO's well-known *length bias*: UltraFeedback's GPT-4 ratings tend to prefer
longer answers, and DPO learns that. Fixes for a GPU run, if it matters: cap or length-normalize, or filter pairs where
chosen is much longer than rejected.

Training batches (4 pairs each, averaged per 10 steps, noisy): margin +0.007 (step 10) → +0.132 (50) → +0.238 (90).

**Side by side, SFT vs DPO** (same prompts, same sampling seed):

| prompt | SFT (E2.2, = DPO step 0) | after DPO (step 100) |
|---|---|---|
| What is the capital of France? | `Paris` | `Paris is the capital of France.` |
| Explain what a computer is to a five-year-old. | `Computer is a computer, a high-performance computing system, and a computer that performs various tasks such as reading, writing, typing, and drawing. …` | `A computer is a computer designed to hold information, perform various tasks, and run programs.` |
| Write a short poem about the ocean. | `Write a short poem about the ocean.` (echo) | `The ocean is a very beautiful planet, and for a long time, it was considered to be a desert. …` (answers, not a poem, nonsense facts) |
| Give me three tips for staying healthy. | `1. Exercise! Exercise helps you to lose weight. Exercise helps to keep you fit. …` (repeats, cut off) | `1. Don't be afraid to take a stand 2. Don't be afraid to take a stand 3. Be open minded …` (off topic, cut off) |

- **Takeaway (M2.3 acceptance: met):** the held-out reward margin rises 0 → +0.25 → +0.30 and the policy picks the
  higher-rated answer on 63% of unseen pairs, so DPO learned the preference signal. Effect on the samples is
  stylistic: full-sentence answers ("Paris is the capital of France.") and no echo on these prompts, which matches
  what UltraFeedback's GPT-4 ratings reward, plus longer answers (length bias, table above). Content is still 124M-level, and 4 prompts with one seed is anecdotal.
  400 pairs on a CPU is a very small run; `configs/dpo.yaml` (16,000 pairs on a GPU) is the real one.

### E2.4 — SFT + DPO on our own 124M (E1.3b), Kaggle T4 (2026-11-21)
- **Where:** the Phase 2 cell of `notebooks/kaggle_train.ipynb` (`RUN_PHASE2 = True`), one T4, fp16. Full configs:
  SFT `configs/sft.yaml` (Dolly-15k, 900 steps × 32 conversations ≈ 2 epochs, lr 1e-4), then DPO `configs/dpo.yaml`
  (UltraFeedback pairs ≤ 1,024 tokens: 48,027 train; 500 steps × 32 pairs = 16,000 pairs, 0.33 epochs, beta 0.1,
  lr 5e-6). SFT took 14 min, DPO 55 min; the whole session ~1.5 h including the base-model eval.
- **SFT** held-out loss (295 Dolly val conversations): **3.300 → 2.909**; answers end with `<|end|>` on 0% → 75–100%
  of the 4 sample prompts. Our base starts higher than OpenAI's GPT-2 did in E2.2 (2.95): Dolly reads more like
  WebText than like FineWeb-Edu.
- **DPO** on 200 held-out pairs:

| step | val DPO loss | reward accuracy | reward margin |
|---:|---:|---:|---:|
| 0 (= SFT model) | 0.6931 | n/a | +0.000 |
| 100 | 0.6935 | 70.0% | +0.277 |
| 200 | 0.7671 | 68.0% | +0.329 |
| 300 | 0.6331 | 63.5% | +0.461 |
| 400 | 0.5880 | 67.5% | +0.569 |
| 500 | **0.5869** | **67.0%** | **+0.580** |

  The loss rose at step 200 while the mean margin kept growing: a few pairs swung far the wrong way. By step 500 it's
  well below ln 2.

**Side by side** (the training logs' eval samples; same prompts, one sample each):

| prompt | SFT (step 900) | SFT + DPO (step 500) |
|---|---|---|
| What is the capital of France? | `The capital of France is Paris` | `The capital of France is Paris` |
| Give me three tips for staying healthy. | `1. Eat a well-balanced diet that is low in sugar, high in fruits and vegetables … 2. Eat plenty of whole foods. … 3. Get enough sleep. Drink a balanced diet …` | `1. Eat healthy food 2. Eat healthy food 3. Drink water 4. Drink water 5. Eat healthy food` |
| Write a short poem about the ocean. | `I heard a lot of people call me a "mulch." … The ocean is not a nice place. …` | `The ocean has always been a place where you can explore the ocean. …` (prose, not a poem) |
| Explain what a computer is to a five-year-old. | `There are three main computer programming languages: Java, Java, and Python. …` | `A computer is a machine that can take a human, a human, and a machine …` (loops, hits the 200-token cap) |

- **Takeaway:** both stages did what their losses say: SFT taught the chat format (ends its turn, answers instead of
  continuing the prompt); DPO learned UltraFeedback's preferences on unseen pairs (67% accuracy, margin +0.58). On
  these 4 prompts DPO didn't make the answers better: two got loopier, and it ended its turn less often (75% → 50%),
  the same length bias as E2.3. Facts and reasoning stay at 124M level. Four prompts with one sample each is
  anecdotal; `scripts/eval_chat.py` on 50 held-out prompts would settle it (needs the two checkpoints, ~3 GB).
- The notebook's last cell (chat demo) failed with `No module named 'minillm'`: a `pip install -e` is only seen by
  new Python processes, and every earlier step ran as a subprocess. Both checkpoints were saved before it. The
  notebook now adds `/tmp/minillm/src` to `sys.path`.

## Scale-up — bigger models on new FineWeb-Edu text

### E3.1 — Llama-style 253M (S1), Kaggle 2× T4 — ✅ val 3.005, ARC-Easy 0.535, LAMBADA 0.257
- `configs/llama_250m.yaml`: 16 layers × 1024, RoPE + RMSNorm + SwiGLU, 253,133,824 params. 9,650 steps × 524,288
  tokens = 5.06B tokens (FineWeb-Edu tokens 2.5B–7.6B: text the 124M never saw), same val split as E1.3b.
- **Speed:** 16,500–16,800 tok/s (31.3–31.7 s/step), MFU ~22%: half the 124M's tokens/s for 2× the params.
  Sessions 6–7 got slower nodes: ~15,000 tok/s (35.0 s/step), MFU ~20%; sessions 8–9 faster ones: 17,200–18,300
  tok/s (28.7–30.4 s/step), MFU 23–24%.
- Runs in ~10 h sessions alternating between our Kaggle account and a teammate's (30 GPU-h/week each); every session
  resumes from the previous one's checkpoint (`kernel_sources`). Handoffs are pushed by a local script.

| session | notebook | ran (local time) | steps | val at end |
|---|---|---|---:|---:|
| 1 | ours, main | Sat 21 Nov 17:42 → Sun 03:44 | 0 → 1,144 | 3.704 |
| 2 | teammate, main | Sun 06:33 → 16:37 | 1,144 → 2,310 | 3.408 |
| 3 | ours, main | Sun 20:01 → Mon 05:50 | 2,310 → 3,449 | 3.286 |
| 4 | teammate, main | Mon 06:16 → 16:17 | 3,449 → 4,576 | 3.204 |
| 5 | teammate, second notebook | Mon 19:37 → Tue ~04:50 | 4,576 → 5,606 | 3.154 |
| 6 | teammate, main | Sun 29 Nov ~01:21 → ~11:24 (queued 5 h 15 m) | 5,606 → 6,646 | 3.110 |
| 7 | ours, main | Sun 12:15 → 22:26 (queued 50 min) | 6,646 → 7,666 | 3.078 |
| 8 | teammate, main | Mon 30 Nov 01:14 → 11:13 (queued 2 h 45 m) | 7,666 → 8,842 | 3.055 |
| 9 | ours, main | Mon 16:18 → 22:48, then the final eval | 8,842 → 9,650 | **3.046** |

| step | tokens | train | val |
|---:|---:|---:|---:|
| 0 | 0 | 11.041 | 11.047 |
| 500 | 262M | 4.423 | 4.434 |
| 1000 | 524M | 3.739 | 3.787 |
| 1500 | 786M | 3.531 | 3.566 |
| 2000 | 1.05B | 3.427 | 3.464 |
| 2500 | 1.31B | 3.342 | 3.385 |
| 3000 | 1.57B | 3.281 | 3.329 |
| 3500 | 1.84B | 3.231 | 3.285 |
| 4000 | 2.10B | 3.193 | 3.244 |
| 4500 | 2.36B | 3.166 | 3.211 |
| 5000 | 2.62B | 3.132 | 3.184 |
| 5500 | 2.88B | 3.105 | 3.157 |
| 5606 | 2.94B | 3.103 | 3.154 |
| 6000 | 3.15B | 3.084 | 3.139 |
| 6500 | 3.41B | 3.063 | 3.117 |
| 7000 | 3.67B | 3.042 | 3.096 |
| 7500 | 3.93B | 3.027 | 3.082 |
| 7666 | 4.02B | 3.021 | 3.078 |
| 8000 | 4.19B | 3.014 | 3.073 |
| 8500 | 4.46B | 3.003 | 3.060 |
| 9000 | 4.72B | 2.994 | 3.053 |
| 9500 | 4.98B | 2.989 | 3.047 |
| 9650 | 5.06B | 2.987 | 3.046 |

- **Vs the 124M:** after the same 2.5B tokens (step 4,800) val is **3.195**, vs E1.3b's 3.351 (3.308 with fp32 eval).
  It passed OpenAI's GPT-2 124M (3.264 on our val) between steps 3,700 and 3,800 (~2.0B tokens).
- **Ops lessons:** a notebook that lists itself in `kernel_sources` stays "Queued" forever (it waits for its own
  run), so back-to-back sessions on one account use a second notebook. The Kaggle CLI silently ignores an expired
  `KAGGLE_API_TOKEN` and acts as the `~/.kaggle` account, so the handoff script checks who it is first. A sleeping or
  rebooting laptop delays handoffs (~6 h lost over 5 sessions) but never a running session.
  On Sat 28 Nov every Kaggle GPU push queued for hours (test kernels with no inputs too, with or without
  `--accelerator`): session 6 waited 5 h 15 m. Queue time costs no GPU quota.
  The laptop's Modern Standby (07:45–16:14 Mon) held the session 8 → 9 handoff for 5 h.
- **Total:** 9 sessions, ~86 GPU-session hours on 2× T4, Sat 21 → Mon 30 Nov (queues and handoffs included: 9 days).

**Final eval** (the notebook's last cell, same session, fp16 on T4; GPT-2 124M re-scored alongside as a control):

| model | params | val loss | perplexity | ARC-Easy acc | acc_norm | LAMBADA acc | LAMBADA ppl |
|---|---:|---:|---:|---:|---:|---:|---:|
| OpenAI GPT-2 124M (control, T4 fp16) | 124M | 3.2645 | 26.2 | 0.4360 | 0.3805 | 0.3216 | 40.1 |
| ours, GPT-2 124M (E1.3b, CPU fp32) | 124M | 3.3083 | 27.3 | 0.4722 | 0.4082 | 0.1929 | 320.0 |
| **ours, Llama-style 253M (E3.1)** | 253M | **3.0052** | **20.2** | **0.5354** | **0.4684** | 0.2571 | 98.5 |

- fp16 on T4 vs fp32 on CPU barely moves GPT-2 here (val 3.2645 vs 3.2643, ARC −0.002, LAMBADA −0.004), so these
  numbers sit in the same table as E3.0's CPU runs.
- **Vs the 124M:** val −0.30, ARC-Easy +0.063, LAMBADA +0.064 (ppl 320 → 99). Twice the params and twice the tokens.
- The training log's val (3.0465) is 0.041 above `eval.py`'s (3.0052): other val batches, as for the 124M (3.351 vs
  3.308).
- **Samples** ("The most important thing to understand about photosynthesis is"): fluent, on-topic paragraphs with
  wrong facts and loops: "it requires the absence of light to produce energy", a numbered list of "types of
  photosynthesis" that repeats one line. Better grammar and structure than the 124M; facts still unreliable.

### E3.0 — Public models of similar size on our eval (reference for the scale-up), 2026-11-29
- **Command:** `python -m minillm.eval --device cpu --models gpt2-medium hf:EleutherAI/gpt-neo-125m
  hf:EleutherAI/pythia-160m hf:HuggingFaceTB/SmolLM-135M hf:EleutherAI/pythia-410m hf:HuggingFaceTB/SmolLM-360M
  hf:facebook/opt-125m hf:facebook/opt-350m` (fp32, laptop CPU, ~8 h). `hf:<repo>` runs a Hugging Face model with
  its own tokenizer; `tests/test_eval.py` checks it reproduces our GPT-2 124M exactly.
- Same setup as E1.5: val = first 262,144 tokens of our FineWeb-Edu val, ARC-Easy full test (2,376), LAMBADA full
  OpenAI test (5,153), zero-shot, windows capped at 1,024 tokens. **Val loss only for GPT-2-tokenizer models**: our
  val shard is GPT-2 token ids, and a loss per token from another tokenizer isn't comparable anyway.

| model | params | training text | val loss | perplexity | ARC-Easy acc | acc_norm | LAMBADA acc | LAMBADA ppl |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **ours, Llama-style 253M (E3.1, final)** | 253M | 5.1B FineWeb-Edu | 3.0052 | 20.2 | 0.5354 | 0.4684 | 0.2571 | 98.5 |
| ours, GPT-2 124M (E1.3b) | 124M | 2.5B FineWeb-Edu | 3.3083 | 27.3 | 0.4722 | 0.4082 | 0.1929 | 320.0 |
| OpenAI GPT-2 124M (E1.5) | 124M | WebText | 3.2643 | 26.2 | 0.4381 | 0.3817 | 0.3256 | 40.1 |
| OpenAI GPT-2 medium | 355M | WebText | **2.9873** | 19.8 | 0.4907 | 0.4268 | 0.4298 | 18.3 |
| EleutherAI GPT-Neo 125M | 125M | 300B Pile | 3.2146 | 24.9 | 0.4373 | 0.3893 | 0.3736 | 30.3 |
| EleutherAI Pythia 160M | 162M | 300B Pile | n/a | | 0.4364 | 0.3826 | 0.3538 | 37.3 |
| EleutherAI Pythia 410M | 405M | 300B Pile | n/a | | 0.5189 | 0.4541 | **0.5164** | **10.8** |
| Meta OPT 125M | 125M | 180B mixed web | n/a | | 0.4352 | 0.3859 | 0.3790 | 26.0 |
| Meta OPT 350M | 331M | 180B mixed web | n/a | | 0.4402 | 0.3893 | 0.4516 | 16.4 |
| Hugging Face SmolLM 135M | 135M | 600B SmolLM-Corpus | n/a | | 0.6162 | 0.5644 | 0.3769 | 32.3 |
| Hugging Face SmolLM 360M | 362M | 600B SmolLM-Corpus | n/a | | **0.7008** | **0.6460** | 0.4576 | 16.3 |

- **Val loss:** the final 253M (3.005) beats every ~125M model with GPT-2's tokenizer (GPT-2 124M 3.264, GPT-Neo
  3.215) and ends 0.018 behind GPT-2 medium (355M, 2.987). This val text is FineWeb-Edu, our training
  distribution, which favours us. The 253M row is from the Kaggle eval (fp16 on T4, see E3.1).
- **ARC-Easy:** the 253M's 0.535 beats GPT-2 medium (0.491), Pythia 410M (0.519) and OPT 350M (0.440), all
  bigger; Pythia and OPT saw 36–60× more tokens. At 124M our 0.472 already beat GPT-2, GPT-Neo, Pythia and OPT
  (0.435–0.438), on 2.5B tokens vs their 180–300B. SmolLM is far ahead (0.616 / 0.701): its 600B-token corpus is FineWeb-Edu itself plus synthetic
  textbooks (Cosmopedia) and Python, i.e. our data recipe at ~100× the tokens.
- **LAMBADA** (fiction) is our weak spot: our 124M gets 0.19 vs 0.33–0.38 for every other ~125M model. At ~350M the
  Pile-trained Pythia 410M leads (0.516). The 253M improves to 0.257 (ppl 98.5) but stays last but one: more
  FineWeb-Edu tokens help, the missing fiction still shows.
- Not run: Cerebras-GPT (111M/256M, Pile, GPT-2 tokenizer) is no longer on Hugging Face (repository not found);
  GPT-2 large (774M) skipped, its 3.2 GB download is over the plan's 2 GB ask-first limit.

### E3.2 — LAMBADA anneal: continue the 253M on fiction (Kaggle 2× T4, 2026-12-01) — LAMBADA 0.257 → 0.274
- **Question:** LAMBADA (novel passages) is the 253M's weak spot and FineWeb-Edu has almost no fiction. Does a
  short continued-pretraining "anneal" on books and stories raise it, and what does it cost?
- **Setup:** `notebooks/kaggle_anneal.ipynb`, `configs/llama_250m.yaml` + `configs/anneal_250m.yaml`,
  `--init_from=` the final E3.1 checkpoint (step 9,650): same weights, fresh AdamW, lr 1e-4 (20 warmup) cosine to
  1e-5, 400 steps × 524,288 = 210M tokens, random windows over a mix directory. Two arms, run in parallel on our
  account and the teammate's:
  - **fiction:** 100M FineWeb-Edu (replay, unseen by the 253M) + 50M PG-19 books + 50M Cosmopedia `stories`
    (see `docs/data_cards.md`), tokenized in the notebook with `prepare_fineweb.py`.
  - **control:** 200M FineWeb-Edu (replay) only: the same anneal without new kinds of text.
- **Training log** (val = random batches of the FineWeb-Edu val shard; train = the arm's own mix):

| step | fiction train | fiction val | control train | control val |
|---:|---:|---:|---:|---:|
| 0 | 3.1960 | 3.0465 | 2.9977 | 3.0465 |
| 100 | 2.9352 | 3.0765 | 2.9835 | 3.0593 |
| 200 | 2.8911 | 3.0754 | 2.9623 | 3.0578 |
| 300 | 2.8668 | 3.0727 | 2.9483 | 3.0531 |
| 400 | 2.8564 | 3.0699 | 2.9413 | 3.0501 |

- **Final eval** (`eval.py`, fp16 on T4, same benchmarks as E3.0/E3.1):

| model | val loss | perplexity | ARC-Easy acc | acc_norm | LAMBADA acc | LAMBADA ppl |
|---|---:|---:|---:|---:|---:|---:|
| 253M before (E3.1) | **3.0052** | **20.2** | **0.5354** | **0.4684** | 0.2571 | 98.5 |
| + control anneal (FineWeb-Edu) | 3.0088 | 20.3 | 0.5320 | 0.4672 | 0.2661 | 95.8 |
| **+ fiction anneal** | 3.0312 | 20.7 | 0.5198 | 0.4651 | **0.2740** | **73.9** |

- **LAMBADA:** +0.017 acc in all, of which about half (+0.009) the control gets too: a fresh short anneal on more
  FineWeb-Edu helps by itself. The fiction adds +0.008 acc (≈1.3 standard errors on 5,153 passages, so small) and
  the clearer signal, last-word perplexity 95.8 → 73.9 (−23%). Still far behind the ~350M public models
  (0.43–0.52), which saw 180–300B tokens with books in them.
- **Cost:** FineWeb-Edu val +0.022 and ARC-Easy −0.012 vs the control (control vs before: +0.004, −0.003).
  The re-warmed lr alone lifts val early (control 3.047 → 3.059 at step 100) and it falls back as lr decays.
- **Samples:** "She opened the door and saw" → the fiction model writes dialogue-driven scenes ("'Good morning,
  sir!' she said. 'What is it?'"); the control writes an encyclopedic biography. Photosynthesis: both still claim it
  "requires the absence of light".
- **Runtime:** fiction ~3.4 h (data prep ~6 min, 28.5–32 s/step, eval ~7 min), control ~3.9 h (33–37 s/step, slower
  node). ~7.3 GPU-session hours in all.

### E3.3 — Second fiction anneal: 800 more steps, ~75% unseen fiction (Kaggle 2× T4, 2026-12-01) — LAMBADA 0.281
- **Setup:** `notebooks/kaggle_anneal.ipynb` with `ARM = 'fiction2'`: `--init_from=` E3.2's fiction checkpoint,
  fresh AdamW, lr 1e-4 (20 warmup) cosine to 1e-5 over 800 steps (419M tokens), `--max_hours=7.5` (not reached).
  Mix: FineWeb-Edu 100M (the 253M's second replay shard, which the fiction arm never saw) + the **next** 150M tokens of PG-19
  (1,962 books) and of Cosmopedia `stories` (369,211 stories), `prepare_fineweb.py --skip_tokens 50_000_000`, so
  no book or story repeats E3.2's. ~75% fiction by tokens.
- **Training log** (val = random batches of the FineWeb-Edu val shard):

| step | 0 | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train (mix) | 2.9208 | 2.8703 | 2.8322 | 2.8034 | 2.7817 | 2.7683 | 2.7554 | 2.7478 | 2.7423 |
| val | 3.0699 | 3.0950 | 3.0999 | 3.1029 | 3.1024 | 3.1016 | 3.0989 | 3.0975 | 3.0970 |

- **Final eval** (`eval.py`, fp16 on T4):

| model | tokens after the 253M | val loss | perplexity | ARC-Easy acc | acc_norm | LAMBADA acc | LAMBADA ppl |
|---|---:|---:|---:|---:|---:|---:|---:|
| 253M before (E3.1) | 0 | **3.0052** | **20.2** | **0.5354** | 0.4684 | 0.2571 | 98.5 |
| + control anneal (E3.2) | 210M | 3.0088 | 20.3 | 0.5320 | 0.4672 | 0.2661 | 95.8 |
| + fiction anneal (E3.2) | 210M | 3.0312 | 20.7 | 0.5198 | 0.4651 | 0.2740 | 73.9 |
| **+ second fiction anneal (E3.3)** | 629M | 3.0578 | 21.3 | 0.5311 | **0.4718** | **0.2810** | **67.7** |

- **LAMBADA:** 0.274 → **0.281**, ppl 73.9 → 67.7: twice E3.2's tokens bought less than half its gain (+0.007
  vs +0.017). In all, 0.257 → 0.281 and ppl −31% for ~630M tokens. Diminishing returns: the public ~350M models'
  0.43–0.52 (E3.0) came from 180–300B tokens with books mixed in from the start, not from an anneal.
- **Cost:** FineWeb-Edu val keeps rising (3.005 → 3.058, +0.053) as the model shifts toward fiction. ARC-Easy did
  not follow it: acc came back to 0.531 and acc_norm 0.472 is the best of the four, so E3.2's ARC drop was likely
  noise (±0.010 on 2,376 questions) or the re-warmed lr, not lost knowledge.
- **Samples:** "She opened the door and saw" → 19th-century-novel dialogue ("'Good-by, madam!' she said. 'I must
  thank you.'"). Photosynthesis is still "requires the absence of light" in the first sample: facts unchanged.
- **Runtime:** 7.4 h on our account (data prep ~3 min, 32 s/step after a 36 s start, eval ~10 min).

### E3.4 — Warmup-stable-decay test: lr 3e-4 held flat (Kaggle 2× T4, 2026-12-02) — worse on every metric
- **Why:** the long 253M continuation will use a warmup-stable-decay schedule (`--wsd_decay_iters`, tested in
  `test_lr_schedule_shape`) so it can stop in any week. This test picks its stable lr.
- **Setup:** `notebooks/kaggle_anneal.ipynb` with `ARM = 'wsd'`, on the teammate's account. `--init_from=` the 253M,
  exactly the E3.2 control's data: FineWeb-Edu shards 0 and 1 (200M tokens, random windows; the 253M's first two
  shards, seen once at the start of its run). 400 steps (210M tokens): lr warmup 50 steps to **3e-4** (0.75× the
  253M's peak), flat to step 300, then 1 − sqrt decay over the last 100 steps to 3e-5. Only the schedule differs from
  the control (1e-4 cosine, 20 warmup).
- **Training log** (val = random batches of the FineWeb-Edu val shard; same data and batches as the control):

| step | 0 | 100 | 200 | 300 | 400 |
|---|---:|---:|---:|---:|---:|
| lr (WSD) | warmup | 3e-4 | 3e-4 | 3e-4 | 3e-5 |
| train, WSD | 2.9977 | 3.0180 | 2.9938 | 2.9717 | 2.9044 |
| val, WSD | 3.0465 | 3.1171 | 3.1366 | 3.1477 | 3.1093 |
| train, control (E3.2) | 2.9977 | 2.9835 | 2.9623 | 2.9483 | 2.9413 |
| val, control (E3.2) | 3.0465 | 3.0593 | 3.0578 | 3.0531 | 3.0501 |

- **Final eval** (`eval.py`, fp16 on T4):

| model | lr schedule | val loss | perplexity | ARC-Easy acc | acc_norm | LAMBADA acc | LAMBADA ppl |
|---|---|---:|---:|---:|---:|---:|---:|
| 253M before (E3.1) | — | **3.0052** | **20.2** | **0.5354** | **0.4684** | 0.2571 | 98.5 |
| + control anneal (E3.2) | 1e-4 cosine | 3.0088 | 20.3 | 0.5320 | 0.4672 | **0.2661** | **95.8** |
| **+ WSD test (E3.4)** | 3e-4 flat, 100-step decay | 3.0694 | 21.5 | 0.5181 | 0.4625 | 0.2525 | 115.3 |

- **Re-warming to 3e-4 is costly and the rise had not stopped:** val +0.071, +0.020, +0.011 per 100 flat steps
  (3.047 → 3.148); the control never rose more than 0.013. The 100-step decay won back 0.038 of the 0.101. Final:
  val +0.064, ARC-Easy −0.017, LAMBADA −0.005 (ppl +17) vs the 253M; worse than the control on every metric.
- **Confound, a small repeated pool:** both arms read the same 200M tokens about once. At 3e-4 train loss on that
  pool fell 0.093 while val rose 0.063 (train–val gap 0.049 → 0.205; control 0.109), so part of the rise is the model
  fitting these 200M tokens. The long run reads ~23B new tokens once, so this test overstates its cost, by an amount
  it cannot measure.
- **For the long run:** stable lr **2e-4** (half the 253M's peak; a judgment call between this test and the
  control's 1e-4, which cost nothing but barely moved), decay over the last ~10–15% of the steps rather than a fixed
  100, and watch stable-phase val: until new data pays back the re-warm it stays above its step-0 value, and a run
  stopped before then ends worse than the 253M even after its decay. If it is not back below by the end of the first
  week, lower the lr.
- **Runtime:** ~3.5 h on the teammate's account (27.8 s/step, the fastest node yet; eval ~10 min).

### E3.5 — Continuing the 253M on 23.5B new tokens (Kaggle 2× T4, both accounts, from 2026-12-05) — in progress
- **Why:** about the same GPU-hours (~400) and predicted loss as a 537M trained from scratch (our Chinchilla-style
  fit: 2.74 vs 2.77), but it builds on the 253M and can stop in any week (warmup-stable-decay).
- **Data** (`notebooks/kaggle_prepare_data.ipynb`, `prepare_fineweb.py --mix`, 2026-12-02): 3 parts, each prepared on
  both accounts on Kaggle CPUs (40–80 min each); the two copies of every part match (documents, shard sizes, tokens
  per source). FineWeb-Edu from crawl CC-MAIN-2023-50 (its own 10 of 30 parquet files per part), the next PG-19 books
  and Cosmopedia stories after E3.2/E3.3's 200M of each, the val shard's documents kept out (data card).

| part | train tokens | FineWeb-Edu | PG-19 | stories | documents read |
|---|---:|---:|---:|---:|---:|
| 1 | 8.0B (80 shards) | 6.80B | 0.600B | 0.600B | 7,346,728 |
| 2 | 8.0B (80 shards) | 6.80B | 0.600B | 0.600B | 7,349,466 |
| 3 | 7.5B (75 shards) | 6.38B | 0.563B | 0.563B | 6,904,260 |

- **Run:** `configs/cont_250m.yaml` on top of `llama_250m.yaml`, `notebooks/kaggle_train.ipynb`: weights of the 253M
  (step 9,650), fresh AdamW, 44,800 steps × 524,288 = 23.5B tokens read in order. lr warmup 360 steps to 2e-4, flat,
  then 1 − sqrt decay over the last 6,000 steps to 2e-5. 28–36 s/step: ~350–450 GPU-h, ~6–7 weeks on two accounts.
- **What to watch:** val starts at the 253M's and rises while the lr re-warms (E3.4). It has to come back below its
  step-0 value during the flat phase; if it hasn't by the end of the first week, lower the lr.
- **Progress so far** (in-training val = random batches of the FineWeb-Edu val shard; `eval.py` runs at the end):

| step | 0 | 1,600 | 2,000 | 4,000 | 6,000 | 8,000 | 10,000 | 12,000 | 14,000 | 16,000 | 18,000 | 20,000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 3.0465 | **3.1365** | 3.1326 | 3.1116 | 3.1041 | 3.0853 | 3.0790 | 3.0655 | 3.0528 | 3.0473 | 3.0346 | 3.0330 |

| quota week | sessions | steps | val at the last step |
|---|---|---|---:|
| 2 Dec (leftover quota) | 1–2 | 0 → 324 | 3.1007 |
| 5–9 Dec | 3–8 | 324 → 7,018 | 3.0970 |
| 12–16 Dec | 9–14 | 7,018 → 13,316 | 3.0545 |
| 19–22 Dec | 15–20 | 13,316 → 20,158 | 3.0355 |

- **Re-warm and recovery:** val peaked at 3.1365 (step 1,600, +0.090) as the lr re-warmed to 2e-4, as E3.4 predicted,
  then fell about 0.005 per 1,000 steps. It dropped below its step-0 value for good around step 15,900 (week 3, not
  week 1 as hoped). The trend was steady, so the lr stayed at 2e-4. Low so far: **3.0301 at step 19,900**. One
  spike at step 18,390 (train loss 3.05, grad norm 0.89) was gone by step 18,500.
- **Throughput:** 27.5–33.3 s/step depending on the Kaggle machine (16–19k tok/s, MFU 22–24%); ~1,000–1,300 steps per
  ~9–10 h session. Sessions alternate between the two accounts, each with 30 GPU-h per week, so a quota week
  gives ~6 sessions (~6,500 steps). The remaining 24,642 steps need ~4 more quota weeks. The decay starts at step
  38,800.
