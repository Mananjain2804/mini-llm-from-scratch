# mini-llm

A GPT-style language model built from scratch — tokenizer, model, training loop, evaluation, sampling —
scaled to ~124M parameters, turned into a chat assistant (SFT + DPO), then a domain fine-tune of an
open-weight model. Full roadmap in [PLAN.md](PLAN.md); current status in [PROGRESS.md](PROGRESS.md).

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

Full training needs a GPU. Free options take the code as a zip, so nothing has to be pushed to GitHub:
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

## Layout

```
src/minillm/   library code (utils, tokenizers, model, training, ...)
tests/         pytest tests — every milestone adds its own
docs/          concepts.md (explanations), data_cards.md (dataset licenses), experiments.md (results)
configs/       YAML experiment configs
scripts/       data preparation scripts
data/, checkpoints/   generated, gitignored
```
