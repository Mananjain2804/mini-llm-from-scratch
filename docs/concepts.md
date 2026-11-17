# Concepts

Plain-English explanations of every concept used in this repo, added as each one first appears in code.

## Reproducibility & seeding (M0.1, `utils.set_seed`)
Training uses randomness everywhere: initial weights, which batches get sampled, dropout, and picking
the next token when generating. Computers make "random" numbers with a deterministic generator started
from a *seed*. Same seed → same sequence → same run. Python, NumPy and PyTorch each keep their own
generator, so we seed all three. This is what lets us say "this change improved val loss" and trust it:
rerun with the same seed and config and you get the same numbers (GPU kernels can still add tiny noise).

## Devices (M0.1, `utils.get_device`)
PyTorch runs the same code on different hardware. `cuda` = NVIDIA GPU (fast, what Colab/Kaggle give you),
`mps` = Apple Silicon GPU, `cpu` = everything else. GPUs do thousands of multiply-adds in parallel, which is
exactly what neural networks are made of — typically 10–100× faster than CPU for training.

## Configs & CLI overrides (M0.1, `utils.load_config`)
Every hyperparameter (learning rate, layers, batch size…) lives in a YAML file under `configs/`, so an
experiment is fully described by *config + seed*. For a quick tweak, override one value from the command
line (`--max_iters=100`) instead of editing the file. Unknown keys raise an error so typos can't silently
do nothing.
