# PROGRESS

## Milestone status

| Milestone | Status | Key result |
|---|---|---|
| M0.1 Repo scaffolding | ✅ Done (2026-11-17) | `pip install -r requirements.txt` OK; `pytest` 2 passed |
| M0.2 Char tokenizer + Shakespeare | ⏳ Next | |
| M0.3 Bigram baseline | — | |
| M0.4 GPT model | — | |
| M0.5 Training loop | — | |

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

## Open issues
- PyYAML parses `6e-4` as a string — write floats in YAML as `6.0e-4` (documented in `load_config`).
