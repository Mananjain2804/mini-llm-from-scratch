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

## Layout

```
src/minillm/   library code (utils, tokenizers, model, training, ...)
tests/         pytest tests — every milestone adds its own
docs/          concepts.md (explanations), data_cards.md (dataset licenses), experiments.md (results)
configs/       YAML experiment configs
scripts/       data preparation scripts
data/, checkpoints/   generated, gitignored
```
