# PLAN.md — Build Our Own LLM From Scratch (Path A → B)

> This file is the master plan for this repository. Work **one phase at a time, one milestone at a time**.
> After each milestone: run its tests, update `PROGRESS.md`, commit, and review the results before starting
> the next milestone. Follow the **Working Rules** section at all times.

---

## 1. Project Overview

**Goal:** Build a GPT-style language model completely from scratch (tokenizer, model, training loop,
evaluation, sampling), scale it to a ~124M-parameter base model, turn it into a chat assistant
(SFT + DPO), then apply the same skills to fine-tune a strong open-weight model for a niche domain
and deploy it.

**Owner context:** College student team (3–5 people), hackathon experience, limited budget.
Primary compute: laptop CPU, free Google Colab / Kaggle GPUs, occasional rented cloud GPU
(Runpod / Vast.ai / Lambda) for short bursts.

**Guiding principles**
1. **Learn by building.** Code must be readable and heavily commented — this is an educational
   project first. Prefer clarity over cleverness.
2. **Small first, then scale.** Every feature must work on a tiny config on CPU before it touches a GPU.
3. **Measure everything.** No change is "better" without a loss curve or eval number to prove it.
4. **Never lose work.** Checkpoint often; all experiments are reproducible from config + seed.
5. **Cheap by default.** Never assume paid compute. Always provide a free-tier path.

---

## 2. Working Rules

1. **Phase gating:** Complete milestones in order. At the end of each milestone, stop and report:
   what was built, test results, how to run it, and what's next. Wait for user approval to continue.
2. **Test before claiming done:** Every milestone has acceptance criteria. Run them. Paste actual
   output (loss values, test results) in the report. Never claim something works without running it.
3. **CPU-runnable tiny configs:** Every training script must have a `tiny` config that finishes in
   under ~5 minutes on a laptop CPU, used for smoke tests and CI.
4. **No silent spending:** Never launch paid cloud jobs or large downloads (>2 GB) without asking.
   When GPU is needed, produce a Colab/Kaggle notebook or a cloud run script and hand it to the user.
5. **Explain as you go:** For every new concept introduced in code (attention, RoPE, AdamW, cosine
   schedule, DPO loss…), add a short docstring/comment explaining *why*, plus an entry in `docs/concepts.md`.
6. **Keep `PROGRESS.md` updated:** milestone status, key metrics, decisions made, open issues.
7. **Git hygiene:** One commit per meaningful step, clear messages. Never commit data, checkpoints,
   or secrets (`.gitignore` them).
8. **Dependencies:** Keep minimal. Pin versions in `requirements.txt`. Core: `torch`, `numpy`,
   `tiktoken`, `tokenizers`, `datasets`, `tqdm`, `pyyaml`, `wandb` (optional), `pytest`.
   Later phases add `transformers`, `peft`, `trl`, `accelerate`, `bitsandbytes`, `gradio`.
9. **Licenses:** Record the license of every dataset and base model used in `docs/data_cards.md`.
10. **When stuck or ambiguous:** Ask the user rather than guessing on anything expensive or irreversible.
    For small choices, pick a sensible default and note it in `PROGRESS.md`.

---

## 3. Repository Structure (target)

```
mini-llm/
├── PLAN.md                 # this file
├── PROGRESS.md             # living status log (updated every milestone)
├── README.md               # how to install / run / reproduce
├── requirements.txt
├── .gitignore              # data/, checkpoints/, wandb/, *.bin, .env
├── configs/
│   ├── char_shakespeare.yaml
│   ├── tiny_test.yaml
│   ├── gpt2_124m.yaml
│   ├── sft.yaml
│   └── dpo.yaml
├── src/minillm/
│   ├── __init__.py
│   ├── tokenizer/
│   │   ├── char_tokenizer.py
│   │   └── bpe.py           # our own BPE implementation (educational)
│   ├── model.py             # GPT model
│   ├── data.py              # memmapped token datasets + loaders
│   ├── train.py             # pretraining loop
│   ├── sample.py            # text generation
│   ├── eval.py              # val loss, perplexity, HellaSwag
│   ├── sft.py               # supervised fine-tuning
│   ├── dpo.py               # preference tuning
│   └── utils.py             # config loading, seeding, logging, checkpointing
├── scripts/
│   ├── prepare_shakespeare.py
│   ├── prepare_fineweb.py
│   ├── prepare_sft_data.py
│   └── prepare_dpo_data.py
├── notebooks/
│   ├── colab_train_124m.ipynb
│   └── colab_qlora_finetune.ipynb
├── tests/
│   ├── test_tokenizer.py
│   ├── test_model.py
│   ├── test_train_smoke.py
│   └── test_sample.py
├── docs/
│   ├── concepts.md          # plain-English explanations of every concept used
│   ├── data_cards.md        # datasets + licenses
│   └── experiments.md       # experiment log: config, loss, notes
├── data/                    # gitignored
└── checkpoints/             # gitignored
```

---

## 4. Phases & Milestones

### PHASE 0 — Setup & Foundations

**M0.1 — Repo scaffolding**
- Create structure above, `requirements.txt`, `.gitignore`, `README.md`, empty `PROGRESS.md`.
- `utils.py`: YAML config loading (with CLI overrides like `--max_iters=100`), global seeding,
  device auto-detect (`cuda` → `mps` → `cpu`), simple logger.
- ✅ *Accept:* `pip install -r requirements.txt` works; `pytest` runs (even if 0 tests).

**M0.2 — Character-level tokenizer + Shakespeare data**
- `scripts/prepare_shakespeare.py`: download TinyShakespeare (~1 MB), 90/10 train/val split,
  save as `uint16` numpy memmaps + `meta.json` (vocab).
- `char_tokenizer.py`: `encode`, `decode`, `vocab_size`.
- ✅ *Accept:* `decode(encode(text)) == text` test passes.

**M0.3 — Bigram baseline**
- Simplest possible model (embedding lookup → logits) trained on Shakespeare.
- Purpose: verify the data pipeline and training loop; establishes a baseline loss (~2.5).
- ✅ *Accept:* val loss drops from ~4.2 to ~2.5; generates gibberish-but-letter-like text.

**M0.4 — GPT model (`model.py`)**
Implement from scratch, commented line by line:
- Token embedding (+ learned positional embedding first; RoPE added in M1.4)
- Causal multi-head self-attention (manual implementation first, then option to use
  `F.scaled_dot_product_attention` for speed — flag `use_flash`)
- MLP (GELU), LayerNorm (pre-norm), residual connections
- Weight tying (token embedding ↔ LM head)
- GPT-2 style init (scaled residual projections)
- `generate()` with temperature, top-k, top-p
- `num_params()` reporting
- ✅ *Accept:* unit tests — output shapes correct; causal mask verified (changing future tokens
  doesn't change past logits); a model can overfit a single batch to near-zero loss.

**M0.5 — Training loop (`train.py`)**
- AdamW (weight decay only on 2D params), linear warmup + cosine decay LR
- Gradient accumulation, gradient clipping (1.0)
- Mixed precision (bf16 autocast on supported GPUs, fp32 on CPU)
- Periodic eval (val loss), periodic sampling, checkpoint save/resume (model + optimizer + step + config + RNG)
- Logging to console + CSV; optional Weights & Biases
- ✅ *Accept:* train char-level GPT (~10M params) on Shakespeare. Val loss < 1.6 on GPU
  (Colab), or a tiny config reaching < 2.0 on CPU. Samples look like Shakespeare-ish English.
  Resume-from-checkpoint test passes.

📍 **Phase 0 deliverable:** Char-level GPT that writes Shakespeare-like text, + `docs/concepts.md`
covering tokenization, embeddings, attention, residuals, layer norm, cross-entropy, AdamW, LR schedules.

---

### PHASE 1 — Real Base Model (~124M params)

**M1.1 — BPE tokenizer**
- `bpe.py`: implement byte-level BPE from scratch (train, encode, decode, save/load) — educational.
- Compare against `tiktoken` GPT-2 encoding for correctness on sample text.
- For actual training use `tiktoken` GPT-2 (vocab 50257, padded to 50304 for efficiency) — faster.
- ✅ *Accept:* own BPE round-trips text; trained on a small corpus, produces sensible merges.

**M1.2 — FineWeb-Edu data pipeline**
- `scripts/prepare_fineweb.py`: stream `HuggingFaceFW/fineweb-edu` (`sample-10BT`) via `datasets`,
  tokenize with multiprocessing, write ~100M-token `uint16` shards; separate val shard.
- Flag `--num_tokens` so it can do a 50M-token test run first. **Ask the user before full 10B download.**
- `data.py`: sharded memmap loader, random or sequential batches, DDP-aware.
- ✅ *Accept:* 50M-token mini version prepared and loadable; token stats printed.

**M1.3 — Scale to GPT-2 124M**
- Config: 12 layers, 12 heads, d_model 768, context 1024, batch ~0.5M tokens (via accumulation).
- Speed: `torch.compile`, flash attention, bf16, TF32. Report tokens/sec and MFU.
- Multi-GPU: DDP via `torchrun` (optional; single-GPU must work).
- `notebooks/colab_train_124m.ipynb` and `scripts/run_cloud.sh` for rented GPUs, with resume support
  (cheap GPUs get preempted).
- Budget guidance: ~10B tokens ≈ a few hours on 8×A100, ~1 day on 1×A100. Offer a reduced
  2.5B-token run as a cheaper option.
- ✅ *Accept:* tiny config smoke test passes on CPU; user runs full training on GPU; val loss
  approaches ~3.3 or lower; samples are coherent English paragraphs.

**M1.4 — Modern architecture upgrades (ablations)**
One at a time, each measured on a short fixed-budget run vs baseline, results logged in `docs/experiments.md`:
- RoPE positional embeddings
- RMSNorm instead of LayerNorm
- SwiGLU MLP
- (optional) Grouped-query attention, QK-norm
- ✅ *Accept:* table of ablation results with loss deltas and conclusions.

**M1.5 — Evaluation**
- `eval.py`: val loss, perplexity, HellaSwag accuracy (GPT-2 124M reference ≈ 29–30%).
- Compare our model vs OpenAI GPT-2 124M weights (loaded via `transformers` into our architecture
  for a sanity check of the model code).
- ✅ *Accept:* eval script outputs a results table; loading GPT-2 weights into our model produces
  matching logits (proves model correctness).

📍 **Phase 1 deliverable:** Our own 124M base model, checkpoint, loss curves, eval table, write-up.

---

### PHASE 2 — Make It an Assistant (SFT + DPO)

**M2.1 — Chat format**
- Special tokens: `<|user|>`, `<|assistant|>`, `<|end|>`; resize embeddings.
- Chat template function; loss masking so only assistant tokens are trained on.
- ✅ *Accept:* unit test confirms masking (user tokens have label -100).

**M2.2 — Supervised Fine-Tuning (`sft.py`)**
- Data: a small, clean open instruction dataset (e.g., Alpaca-cleaned, Dolly-15k, or a subset of
  UltraChat / smoltalk). Record licenses.
- Lower LR, few epochs, eval on held-out instructions.
- ✅ *Accept:* model answers simple instructions in the right format (quality will be limited at 124M — expected).

**M2.3 — Preference tuning (`dpo.py`)**
- Implement the DPO loss from scratch (policy vs frozen reference model), commented with the math.
- Data: a small open preference dataset (e.g., a subset of UltraFeedback binarized).
- ✅ *Accept:* DPO reward margin increases during training; side-by-side samples SFT vs DPO in `docs/experiments.md`.

**M2.4 — Demo**
- `gradio` chat UI loading our checkpoint.
- ✅ *Accept:* `python -m minillm.app` launches a working local chat.

📍 **Phase 2 deliverable:** Our own from-scratch chat model with a demo UI.

---

### PHASE 3 — Domain Model (Path B: fine-tune an open-weight model)

> Our 124M model is a learning tool; for real usefulness we fine-tune a strong open model (1–8B).

**M3.1 — Pick the niche (ask the user)**
Present 3–4 options with pros/cons and data availability, e.g.:
- Indian-language assistant (Hindi / regional language)
- College/course assistant (syllabus, notes, past papers)
- A domain expert (law, agriculture, medicine notes, etc.)
Also pick the base model: survey current open-weight small models (Llama / Qwen / Gemma / Mistral
families, 1–8B) and check their licenses. **Do a fresh check — these change often.**

**M3.2 — Domain dataset**
- Collect → clean → deduplicate (MinHash) → filter → split. Document in `docs/data_cards.md`.
- Synthetic Q&A generation from documents (with quality filtering) if needed.
- Build a held-out eval set (≥100 items) BEFORE training.

**M3.3 — QLoRA fine-tune**
- `peft` + `trl` (or Unsloth for speed on free GPUs); 4-bit base, LoRA adapters.
- `notebooks/colab_qlora_finetune.ipynb` that runs on a free Colab T4.
- ✅ *Accept:* fine-tuned model beats the base model on our eval set; results table.

**M3.4 — RAG comparison**
- Simple RAG pipeline (embeddings + vector store such as FAISS/Chroma) over domain documents.
- Compare: base, base+RAG, fine-tuned, fine-tuned+RAG.
- ✅ *Accept:* comparison table with a clear recommendation.

📍 **Phase 3 deliverable:** A domain model that is measurably better than its base for our use case.

---

### PHASE 4 — Deploy & Publish

**M4.1 — Quantize:** export to GGUF (llama.cpp) and/or AWQ; measure quality drop vs speed gain.
**M4.2 — Serve:** local with Ollama/llama.cpp; multi-user with vLLM; simple REST API (FastAPI).
**M4.3 — Frontend:** web chat UI (Gradio / Streamlit or a small React app).
**M4.4 — Publish:** push models + model cards to Hugging Face Hub; polish README; write a
technical blog post / report (architecture, data, training curves, evals, lessons learned).
- ✅ *Accept:* anyone can reproduce our results from the README; public demo link works.

---

## 5. Timeline (part-time, ~10–15 hrs/week)

| Month | Work |
|---|---|
| 1 | Phase 0 (M0.1–M0.5) |
| 2 | Phase 1 (M1.1–M1.3) |
| 3 | Phase 1 (M1.4–M1.5) + Phase 2 |
| 4–5 | Phase 3 |
| 6 | Phase 4 + write-up |

## 6. Compute & Budget Cheat-Sheet

Training FLOPs ≈ **6 × params × tokens**. Compute-optimal ≈ **20 tokens per parameter**.

| Job | Approx. compute | Free path | Paid path |
|---|---|---|---|
| Char GPT (10M) | minutes | Laptop / Colab | — |
| 124M on 2.5–10B tokens | 5–20 A100-hrs | Colab/Kaggle (slow, with resume) | ~₹500–5,000 rented |
| SFT/DPO on 124M | < 1 GPU-hr | Colab | — |
| 7B QLoRA fine-tune | 2–20 GPU-hrs | Colab T4 + Unsloth | ~₹500–2,000 |

Free/cheap compute sources to check: Kaggle, Google Colab, Google TPU Research Cloud, college GPU
servers, cloud student credits (AWS/GCP/Azure), India's IndiaAI compute portal (verify eligibility).

## 7. Team Roles (suggested)

- **Model/Training lead:** model.py, train.py, ablations
- **Data lead:** tokenizers, data pipelines, cleaning, data cards
- **Eval lead:** eval.py, benchmarks, domain eval set, experiments.md
- **Infra/Deploy lead:** notebooks, cloud scripts, serving, frontend

## 8. Pitfalls to Avoid

- Scaling before the tiny config works perfectly.
- Trusting results without a held-out eval set.
- Training on data you haven't looked at — always inspect samples.
- Losing a long run to preemption — checkpoint every N steps and test resume.
- Ignoring licenses for datasets/base models.
- Data leakage between train and eval sets — deduplicate across splits.

## 9. Definition of Done (whole project)

- [ ] Char-level GPT trained, samples in README
- [ ] Own BPE tokenizer implemented and tested
- [ ] 124M base model trained, evaluated, GPT-2-weights correctness check passes
- [ ] Architecture ablations documented
- [ ] SFT + DPO chat model with demo UI
- [ ] Domain fine-tuned model beating its base on our eval set
- [ ] Quantized, deployed, published on Hugging Face with model cards
- [ ] Final write-up / blog post

---

## 10. Kickoff Instruction

**Start with Phase 0, Milestone M0.1.** Scaffold the repo, then proceed through
M0.2–M0.5, stopping after each milestone to report results and wait for approval.
