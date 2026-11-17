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

## Layout

```
src/minillm/   library code (utils, tokenizers, model, training, ...)
tests/         pytest tests — every milestone adds its own
docs/          concepts.md (explanations), data_cards.md (dataset licenses), experiments.md (results)
configs/       YAML experiment configs
scripts/       data preparation scripts
data/, checkpoints/   generated, gitignored
```
