# mini-llm-from-scratch

A GPT-style language model built from scratch in PyTorch: tokenizer, model, training loop, evaluation, sampling,
chat fine-tuning (SFT + DPO) and a demo. It started as a 0.8M-parameter Shakespeare model on a laptop CPU and grew
to a **253M-parameter Llama-style model trained on 5B+ tokens using only free Kaggle GPUs (2× T4)**.

Every number below comes from a run recorded in [docs/experiments.md](docs/experiments.md). The roadmap is in
[PLAN.md](PLAN.md) and the milestone log in [PROGRESS.md](PROGRESS.md).

## Results

Our models against OpenAI's checkpoints of similar size, all scored with our own `eval.py`. Val loss is on
held-out FineWeb-Edu text, and ARC-Easy and LAMBADA are accuracy (higher is better):

| model | params | training tokens | val loss ↓ | ARC-Easy ↑ | LAMBADA ↑ |
|---|---:|---:|---:|---:|---:|
| OpenAI GPT-2 small (reference) | 124M | — | 3.264 | 0.438 | 0.326 |
| **Our GPT-2 124M** (E1.3b) | 124M | 2.5B | 3.308 | 0.472 | 0.193 |
| **Our Llama-style 253M** (E3.1) | 253M | 5.06B | 3.005 | 0.535 | 0.257 |
| … + two fiction anneals (E3.3) | 253M | +0.63B | 3.058 | 0.531 | 0.281 |
| OpenAI GPT-2 medium (reference) | 355M | — | 2.987 | 0.491 | 0.430 |

- Both our models beat OpenAI's on ARC-Easy, and the 253M nearly matches GPT-2 medium's val loss with 30% fewer
  parameters. LAMBADA (story endings) stays our weak spot: FineWeb-Edu has little fiction, which the anneals
  partly fix.
- **In progress (E3.5):** the 253M continues on 23.5B new tokens (44,800 steps). At step 20,158 (45%) its
  in-training val loss is 3.0355, below the 3.0465 it started at, after the usual rise while the learning rate
  re-warmed.
- **Architecture ablations** (char-level, 3 seeds each): RoPE −0.163, SwiGLU −0.098 and QK-norm −0.065 val loss
  against the GPT-2 baseline; RoPE + RMSNorm + SwiGLU together −0.259.
- **Chat model:** SFT on Dolly-15k, then DPO on UltraFeedback, on our own 124M. DPO's held-out reward accuracy
  is 67%. Right chat format, with the content you'd expect from a 124M model.

## What's inside

- **Tokenizers:** a character-level tokenizer, and a byte-level BPE written from scratch whose encoder matches
  `tiktoken`'s GPT-2 output token for token.
- **Model:** a GPT with switches for RoPE, RMSNorm, SwiGLU, QK-norm and grouped-query attention. It loads
  OpenAI's GPT-2 weights; logits match Hugging Face's to within 2.4e-4.
- **Training:**
  - AdamW, with warmup + cosine or warmup-stable-decay schedules.
  - Gradient accumulation and clipping.
  - Mixed precision: bf16, or fp16 + GradScaler on T4s.
  - `torch.compile` and multi-GPU DDP.
  - Atomic checkpoints with exact resume, and a wall-clock stop for Kaggle's session limit.
- **Data:** streaming FineWeb-Edu preparation, mixing several datasets by token share, and sharded memmap
  loaders.
- **Evaluation:** val loss and perplexity, ARC-Easy and LAMBADA, scored the way lm-evaluation-harness does.
  Any Hugging Face causal LM can be scored too.
- **Chat:** a chat template with loss masking, SFT and DPO written from scratch, and a local Gradio demo.
- **Free-GPU workflow:** Kaggle notebooks that chain 10-hour sessions on 2× T4, so long runs fit in the free
  quota.

## Documentation

| file | what's in it |
|---|---|
| [PLAN.md](PLAN.md) | roadmap: phases, milestones, acceptance criteria |
| [PROGRESS.md](PROGRESS.md) | milestone status, key results and every design decision |
| [docs/experiments.md](docs/experiments.md) | every run: setup, training logs, eval tables, samples |
| [docs/concepts.md](docs/concepts.md) | plain explanations of attention, RoPE, AdamW, DPO and more |
| [docs/data_cards.md](docs/data_cards.md) | every dataset and model used, with its license |
| [docs/kaggle.md](docs/kaggle.md) | running long jobs on free Kaggle GPUs from the CLI |
| [docs/phase3.md](docs/phase3.md) | research notes for the domain fine-tune |

## Install

Python 3.10+.

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux / Mac:  source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` also installs this repo as an editable package (`-e .`), so `import minillm`
and `python -m minillm.<module>` work from anywhere.

> On Linux, `pip install torch` pulls the large CUDA build. For a CPU-only laptop, install torch first
> from `https://download.pytorch.org/whl/cpu`. On Windows/Mac the default wheel is already small.

## Test

```bash
pytest
```

## Phase 0: character-level Shakespeare

```bash
python scripts/prepare_shakespeare.py                 # download + tokenize (1 MB)
python -m minillm.bigram                              # baseline, ~10 s, val ~2.49
python -m minillm.train configs/tiny_test.yaml        # tiny GPT on CPU, ~1.5 min, val ~1.92
python -m minillm.train configs/char_shakespeare.yaml # 10.7M GPT, GPU recommended, val < 1.6
python -m minillm.sample --ckpt=checkpoints/tiny_test/ckpt.pt --prompt=ROMEO: --temperature=0.7
```

Any config value can be overridden on the command line: `--max_iters=500 --lr=3e-4`.
Resume an interrupted run with the same command plus `--resume=True`.
Each run writes `train.log`, `log.csv` (loss curve) and `ckpt.pt` to its `out_dir`.

Sample from the tiny CPU model (val 1.92, 0.8M params, 92 s of training):
```
ROMEO:
As priral not up that all that distering and this
and to thou didle det shall son kind all why it
The dear dath dusight, if do bed heard hard,
```

Sample from `configs/char_shakespeare.yaml` on a free Kaggle T4 (val 1.47, 10.7M params, 6.6 min of training):
```
ROMEO:
All that I will beat a sail of mine eyes,
Unless her triumphant her brother use to the friends
Hath sworn my father, and I meet thee to thy heart
On thy liberty in the neck. Thou mayst very good
...
DUKE OF YORK:
And I must resolve the duke.

DUCHESS OF YORK:
But when I am so strange?
```

## Phase 1: GPT-2 124M on FineWeb-Edu

```bash
python scripts/prepare_fineweb.py --num_tokens 50000000          # mini version (100 MB) for CPU experiments
python -m minillm.tokenizer.bpe                                  # our own BPE: train on Shakespeare, check vs GPT-2
```

Full training needs a GPU. Kaggle and Colab take the code as a zip:
```bash
git archive --format=zip -o minillm_code.zip HEAD    # the code only (no data/checkpoints), ~0.3 MB
```
- **Free, Kaggle (recommended free path):** [notebooks/kaggle_train.ipynb](notebooks/kaggle_train.ipynb).
  2× T4, sessions of ~10.5 h (30 GPU-h/week quota): the 124M took 4, the 253M needs ~9. Upload the zip as a private
  Kaggle Dataset; each session carries the checkpoint forward as the notebook's output, the data comes from
  `notebooks/kaggle_prepare_data.ipynb` (CPU only), and training stops itself 2 h before Kaggle's 12 h limit. Instructions are in the notebook's first cell. Can also run Phase 2.
- **Free, Colab:** [notebooks/colab_train_124m.ipynb](notebooks/colab_train_124m.ipynb), a T4 run of 2.5B tokens, with data
  and checkpoints on Google Drive (put the zip at `MyDrive/minillm/minillm_code.zip`). Re-running the training cell
  resumes after a disconnect. Good for the quick char-model GPU check (Part A) and Phase 2 (Part C).
- **Rented GPUs (Linux):** `bash scripts/run_cloud.sh [num_tokens]`. Prepares data, then trains with `torchrun` on
  all GPUs. Safe to re-run after preemption.
- **By hand:** `torchrun --standalone --nproc_per_node=8 -m minillm.train configs/gpt2_124m.yaml`

Architecture ablations (RoPE, RMSNorm, SwiGLU, QK-norm, GQA vs the GPT-2 baseline; ~1 h on a laptop CPU):
```bash
python scripts/run_ablations.py
```
Any switch can also be used in a real run, e.g. a Llama-style 124M:
`--pos_emb=rope --norm=rmsnorm --mlp=swiglu`.

Evaluation (val loss / perplexity on FineWeb-Edu, ARC-Easy and LAMBADA accuracy; the benchmarks download ~2 MB
from Hugging Face on first use; `--bench 500` = first 500 examples each, `--bench -1` = skip them):
```bash
python -m minillm.eval --models gpt2 checkpoints/gpt2_124m/ckpt.pt
```
`gpt2` = OpenAI's weights loaded into *our* model code; `pytest tests/test_eval.py` checks that its logits match
Hugging Face's GPT-2 (max diff 2.4e-4).

## Phase 2: chat model (SFT + DPO + demo)

```bash
python scripts/prepare_sft_data.py      # Dolly-15k -> data/sft/ (13 MB)
python -m minillm.sft configs/sft.yaml --init_from=checkpoints/gpt2_124m/ckpt.pt   # or --init_from=gpt2
python scripts/prepare_dpo_data.py      # UltraFeedback pairs -> data/dpo/ (~233 MB download)
python -m minillm.dpo configs/dpo.yaml --init_from=checkpoints/sft/ckpt.pt
python -m minillm.app --ckpt=checkpoints/dpo/ckpt.pt     # chat UI at http://127.0.0.1:7860
python scripts/eval_chat.py gpt2 checkpoints/sft/ckpt.pt checkpoints/dpo/ckpt.pt   # held-out check
```
The configs are sized for a GPU (Part C of the Colab notebook runs both). CPU demo settings are in
`docs/experiments.md` (E2.2, E2.3).

## Scale-up: Llama-style 253M

```bash
# 5.06B FineWeb-Edu tokens the 124M never saw (~10 GB of shards)
python scripts/prepare_fineweb.py --skip_tokens 2_500_000_000 --num_tokens 5_100_000_000
torchrun --standalone --nproc_per_node=2 -m minillm.train configs/llama_250m.yaml --resume=True --max_hours=10
```
16 layers × 1024 wide, with RoPE, RMSNorm and SwiGLU (the best combination from the ablations): 253,133,824
parameters. On Kaggle's 2× T4 it took 9 sessions of ~10 h. `notebooks/kaggle_train.ipynb` runs one session,
resumes from the previous session's output, and saves before Kaggle's time limit.

The continuation (E3.5) stacks `configs/cont_250m.yaml` on top of `llama_250m.yaml`. It mixes FineWeb-Edu, PG-19
books and Cosmopedia stories inside the shards (`prepare_fineweb.py --mix`) and uses a warmup-stable-decay schedule,
so the run can stop cleanly in any week.

## Status

| phase | what | status |
|---|---|---|
| 0 | char-level Shakespeare: tokenizer, bigram, GPT, training loop | done |
| 1 | GPT-2 124M on FineWeb-Edu: BPE, data pipeline, DDP, ablations, eval | done |
| 2 | chat model: chat format, SFT, DPO, Gradio demo | done |
| scale-up | Llama-style 253M (done), fiction anneals (done), 23.5B-token continuation | in progress (45%) |
| 3 | domain fine-tune of an open-weight model | planned |
| 4 | deploy: KV cache, quantization, model cards | planned |

## Layout

```
src/minillm/          library: tokenizers, model, data, train, eval, sample, chat, sft, dpo, app
tests/                pytest tests; every milestone adds its own
configs/              YAML configs, from tiny_test (CPU, minutes) to llama_250m and cont_250m
scripts/              data preparation, ablations, chat eval, cloud run script
notebooks/            Kaggle and Colab notebooks for the GPU runs
docs/                 experiments, concepts, data cards, Kaggle guide, research notes
data/, checkpoints/   generated, gitignored
```

## License

The code is released under the [MIT License](LICENSE). Datasets and pretrained weights keep their own licenses;
see [docs/data_cards.md](docs/data_cards.md).
