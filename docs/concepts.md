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

## Tokenization (M0.2, `tokenizer/char_tokenizer.py`)
Neural networks only do arithmetic on numbers, so text is first split into pieces (*tokens*) and each
piece gets an integer ID. The list of all possible pieces is the *vocabulary*. Our first tokenizer is
character-level: each character is a token, so Shakespeare needs only 65 IDs (letters, digits, punctuation,
space, newline). It's easy to understand but makes sequences long (one ID per letter). Real LLMs use
*subword* tokenizers (BPE, M1.1) where frequent chunks like `" the"` or `"ing"` are a single token.
`encode` = text → IDs, `decode` = IDs → text; the basic correctness test is `decode(encode(x)) == x`.

## Train / validation split (M0.2, `scripts/prepare_shakespeare.py`)
We hold back 10% of the data (*validation set*) and never train on it. Training loss tells you how well
the model fits text it has seen; validation loss tells you how well it handles *new* text, which is what we
actually care about. If train loss keeps falling but val loss rises, the model is memorizing (*overfitting*).
We split by position (last 10% of the file) rather than randomly so no val sentence leaks into training.

## Memory-mapped token files (M0.2, `train.bin` / `val.bin`)
Token IDs are saved as a flat binary array of `uint16` (2 bytes each, enough for vocab < 65,536).
`np.memmap` opens such a file as if it were an array, but only reads the parts you index from disk.
That lets the same loader handle 1 MB of Shakespeare and, later, 10+ GB of web text without needing the
whole thing in RAM.
