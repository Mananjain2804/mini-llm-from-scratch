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

## Next-token prediction & batches (M0.3, `data.get_batch`)
A language model is trained on one task: given the tokens so far, predict the next one. We cut random
windows of `block_size` tokens from the data; the targets are the same window shifted by one. A window of
8 tokens therefore holds 8 training examples ("after token 1 comes 2", "after 1,2 comes 3", …). Several
windows are stacked into a *batch* so the computer processes them in parallel.

## Logits, softmax, cross-entropy (M0.3, `bigram.py`)
For each position the model outputs one raw score (*logit*) per vocabulary entry. *Softmax* turns scores
into probabilities: exponentiate each, divide by the sum. *Cross-entropy loss* is `-log(probability the model
gave to the correct next token)`, averaged over all positions. Perfect prediction → loss 0; uniform guessing
over V tokens → loss `ln(V)` (4.17 for our 65 characters). That's why every from-scratch run should start
near `ln(V)`: much higher means the initialization is broken. Lower loss = the model is less "surprised" by real text.

## Bigram model (M0.3)
The simplest possible language model: a V×V table where row *i* is the logits for what follows token *i*.
It sees only one token of context, so it learns letter-pair statistics ("q" → "u", "." → " ") and nothing more.
It's the baseline every real model must beat (Shakespeare val loss ≈ 2.49).

## Gradient descent & backprop (M0.3)
Training = repeatedly: compute the loss on a batch, compute how much each parameter affects the loss (the
*gradient*, done automatically by `loss.backward()`, a.k.a. backpropagation), then nudge every parameter a
little in the direction that lowers the loss (`optimizer.step()`). The *learning rate* sets the nudge size.
We use the AdamW optimizer, which adapts the step size per parameter (more in M0.5).

## Sampling (M0.3, `generate`)
To generate text, feed the model a start token, turn its logits into probabilities, *randomly sample* the
next token from them (rather than always taking the most likely one, which tends to loop), append it, repeat.
