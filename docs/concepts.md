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

## Byte-Pair Encoding, BPE (M1.1, `tokenizer/bpe.py`)
A subword tokenizer that is *learned from data*. Start with the 256 possible bytes as the vocabulary (UTF-8
bytes, so any language or emoji works and nothing is ever "unknown"). Count every adjacent pair of tokens in
the training text, merge the most frequent pair into a new token, and repeat until the vocabulary is the size
you want. On Shakespeare the first merges are `" t"`, `"he"`, `" a"`, … and by merge 11 `" the"` is a single token.
Common words end up as one token; rare words are spelled with a few pieces.
Why bother: the same text becomes ~3× fewer tokens than character-level (GPT-2: 3.09 chars/token on
Shakespeare), so the model sees 3× more text in the same context window and training costs 3× less per character.
To *encode*, split the text, then in each chunk keep merging the adjacent pair that was learned earliest.

## Pre-tokenization (M1.1, GPT-2 split regex)
Before BPE, text is cut into chunks with a regex: words with their leading space (`" world"`), numbers,
punctuation runs, whitespace. Merges never cross chunk boundaries, which stops the tokenizer from learning
junk tokens like `"dog."` or `"the cat"` that glue unrelated things together.

## Vocab size 50257 → 50304 (M1.1/M1.3)
GPT-2's vocabulary is 256 bytes + 50,000 merges + 1 special `<|endoftext|>` = 50,257. We round the model's
embedding table up to 50,304 (a multiple of 64): GPU matrix kernels run noticeably faster on "nice" sizes.
The 47 extra rows are never the target, so the model learns to give them ~0 probability.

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

## Shards, streaming and `<|endoftext|>` (M1.2, `scripts/prepare_fineweb.py`)
Real pretraining data is far bigger than RAM (10B tokens = 20 GB as uint16). We *stream* it: the dataset library
downloads pieces lazily while we iterate, we tokenize each batch of documents, and write tokens into fixed-size
*shards* (~100M tokens each). Shards keep files manageable and let a preparation run grow or be resumed one
shard at a time. Every document starts with the special `<|endoftext|>` token, so the model learns that what
follows it is unrelated to what came before. When a training window spans two documents, the model can tell.

## Random vs sequential batches (M1.2, `data.py`)
*Random* sampling picks windows at random offsets. It's simple and fine when we loop over a small dataset many
times (Shakespeare: ~30 epochs). For big pretraining runs we do about *one* pass over the data, and random
sampling would show some tokens twice and skip ~37% of them. *Sequential* batches walk the shards in order, so
every token is used exactly once per epoch. With several GPUs (DDP), each GPU reads its own disjoint slice. The
loader's position is saved in the checkpoint so a resumed run continues at the exact token.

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

## Embeddings (M0.4, `model.py` `wte`, `wpe`)
An embedding is a learned lookup table: token ID → vector of `n_embd` numbers. Training moves tokens that
behave similarly to nearby vectors. Attention by itself has no notion of order ("dog bites man" = "man bites
dog"), so we also add a *position embedding*: a learned vector for position 0, 1, 2, … added to each token's
vector. (M1.4 swaps this for RoPE.)

## Self-attention (M0.4, `CausalSelfAttention`)
The mechanism that lets tokens use context. Every token produces a *query* ("what am I looking for"), a
*key* ("what I contain") and a *value* ("what I pass on"). A token's output is an average of all visible
tokens' values, weighted by how well its query matches their keys (`softmax(q·k / √d)`). The `√d` keeps the
scores from getting so large that softmax becomes a hard one-hot, which kills gradients.

## Causal mask (M0.4)
When training to predict the next token, position *t* must not see positions after *t*, or it could just copy
the answer. We set those attention scores to −∞ before softmax so their weight is exactly 0. Our test checks
this directly: changing future tokens must not change any earlier logits.

## Multi-head attention (M0.4)
Instead of one attention over the full vector, split it into `n_head` smaller heads that attend independently,
then concatenate. Different heads learn different relationships (previous word, matching bracket, speaker name)
for the same compute.

## Flash / fused attention (M0.4, `use_flash`)
`F.scaled_dot_product_attention` computes exactly the same thing as the manual version but in one fused GPU
kernel that never stores the full T×T score matrix. Same result (tested), much faster and less memory.

## MLP & GELU (M0.4, `MLP`)
After attention mixes information *between* tokens, a small 2-layer network processes each token *separately*:
expand to 4× width, apply a non-linearity, project back. GELU is a smooth ReLU. Without a non-linearity, stacked
layers would collapse into one linear map. Most of the parameters live here.

## Residual connections (M0.4, `Block`)
Each sublayer computes `x = x + f(x)` instead of `x = f(x)`. The layer only has to learn a *change* to x, and
gradients flow straight through the `+` to early layers. This is what makes deep networks trainable at all.

## Layer normalization, pre-norm (M0.4)
LayerNorm rescales each token's vector to mean 0 / variance 1 (then applies a learned scale and shift). This keeps
activations in a healthy range as depth grows. *Pre-norm* (GPT-2) normalizes the input of each sublayer,
`x + f(LN(x))`, leaving the residual path untouched, which trains more stably than the original post-norm.

## Weight tying (M0.4)
The input embedding (ID → vector) and the output layer (vector → score per ID) both describe "what each token
means", so they share one matrix. That saves `V × C` parameters (38M at GPT-2 size) and usually helps slightly.

## GPT-2 initialization (M0.4, `_init_weights`)
Weights start as small random normals (std 0.02) so initial predictions are near-uniform (loss ≈ ln V). The
output projection of every residual branch is scaled further by `1/√(2·n_layer)`: each layer adds two branches
onto the residual stream, and without this the stream's variance would grow with depth.

## Dropout (M0.4)
During training, randomly zero a fraction of activations so the network can't rely on any single path, a
defense against overfitting small datasets. Disabled at eval time (`model.eval()`). Big pretraining runs on
huge data use 0.

## AdamW & weight decay (M0.5, `train.configure_optimizer`)
Plain gradient descent uses one step size for every parameter. *Adam* keeps a running average of each
parameter's gradient (momentum, `beta1`) and of its squared gradient (`beta2`), and divides one by the square
root of the other. Parameters with consistently small gradients get relatively bigger steps, noisy ones smaller.
*Weight decay* shrinks every weight slightly toward 0 each step, a regularizer that prefers simpler
solutions. *AdamW* applies the decay directly to the weights rather than mixing it into the gradient
(which Adam's rescaling would distort). We decay only 2-D weight matrices and embeddings, not biases or
LayerNorm gains: those just shift and scale, and pulling them to 0 hurts.

## Learning-rate schedule: warmup + cosine decay (M0.5, `train.get_lr`)
*Warmup:* at the start the weights are random, gradients are large and erratic, and Adam's statistics are
empty, so a full-size LR can blow the model up. We ramp linearly from ~0 to the peak over `warmup_iters`.
*Cosine decay:* then lower the LR smoothly along half a cosine wave down to `min_lr`. Large steps early make
fast progress; small steps late let the model settle into a minimum instead of bouncing around it.

## Gradient accumulation (M0.5)
Large batches give smoother gradients but may not fit in GPU memory. Run several small *micro-batches*, let
their gradients add up in `.grad`, and step the optimizer once. Dividing each micro-loss by the number of
micro-batches makes the result identical to one big batch. The 124M model uses this to get ~0.5M tokens per step.

## Gradient clipping (M0.5)
If the total gradient norm (the length of the giant vector of all gradients) exceeds 1.0, scale it down to 1.0.
A rare bad batch can produce a huge gradient; clipping keeps one such step from wrecking the model. Watching
the logged `norm` is also a good health check: steadily rising norms or spikes signal instability.

## Mixed precision: bf16 / fp16 autocast (M0.5, `train.pick_dtype`)
GPUs do 16-bit math much faster than 32-bit and it uses half the memory. *Autocast* runs matmuls in 16-bit
while keeping sensitive operations (softmax, losses, weight updates) in fp32. **bf16** has fp32's range, so it
just works (A100/L4/RTX 30xx+). **fp16** (T4 on free Colab/Kaggle) has a small range, so tiny gradients can
round to 0. A *GradScaler* multiplies the loss up before backward and divides the gradients back down
afterwards. On CPU we stay in fp32.

## Checkpointing & exact resume (M0.5)
Every `eval_interval` steps we save model weights, optimizer state (Adam's running averages), GradScaler
state, the step number, the config and **all RNG states**. Restoring all of that makes a resumed run produce
*bit-identical* weights to one that was never interrupted, and we test exactly that. Saves are atomic (write a
temp file, then rename) so a preempted cloud GPU can never leave a half-written checkpoint.

## Distributed Data Parallel, DDP (M1.3, `train.py`)
With N GPUs, `torchrun` starts N processes. Each holds a full copy of the model, reads a *different* slice of
the data, and computes its own gradients. After backward, the gradients are averaged across all GPUs
(*all-reduce*), so every copy takes the identical optimizer step and the copies stay in sync. N GPUs ≈ N× tokens
per second. With gradient accumulation we only all-reduce on the last micro-step, since syncing every micro-step
would waste bandwidth. Our test checks that 2 processes × 2 micro-steps give the same weights as 1 process × 4.

## torch.compile (M1.3)
Normally PyTorch runs each operation as a separate GPU kernel, writing every intermediate result to memory and
reading it back. `torch.compile` traces the whole model once and generates fused kernels, so far fewer trips to
memory. That's typically 1.3–2× faster. The first steps are slow while it compiles. It needs a Linux GPU machine in
practice, so it's off in the CPU configs.

## TF32 (M1.3)
On Ampere+ GPUs, fp32 matrix multiplies can run on tensor cores with a shorter (10-bit) mantissa: several times
faster, and the precision loss doesn't matter for training. One line:
`torch.set_float32_matmul_precision("high")`. (Mostly relevant for any ops autocast leaves in fp32.)

## Tokens/sec and MFU (M1.3)
*Tokens/sec* is the raw training speed. *MFU (Model FLOPs Utilization)* = useful math done ÷ the GPU's peak
math. Training costs ≈ `6 × params` FLOPs per token (forward 2×, backward 4×), plus attention. So at
124M params and 30k tok/s we do ~23 TFLOP/s; on a T4 (65 TFLOP/s fp16 peak) that's ~35% MFU. 40–50% is very good;
below ~20% means something (data loading, small batches, no compile) is holding the GPU back.

## Compute budget: FLOPs ≈ 6 × N × D (M1.3)
Training a model with N parameters on D tokens costs about 6·N·D FLOPs. GPT-2 124M on 10B tokens ≈ 7.4×10¹⁸ FLOPs.
An A100 doing ~150 TFLOP/s of useful work needs ~14 hours; a T4 at ~23 TFLOP/s needs ~4 days. Hence the 2.5B-token
option. *Chinchilla* scaling says compute-optimal training uses ~20 tokens per parameter (124M → ~2.5B tokens);
training longer than that still helps, with diminishing returns per FLOP.

## RoPE: rotary position embedding (M1.4, `pos_emb: rope`)
Instead of *adding* a learned position vector to each token, rotate the query and key vectors by an angle
proportional to their position (each pair of dimensions spins at its own frequency). The dot product of two
rotated vectors depends only on the *difference* of their angles, so attention scores depend on the relative
distance between tokens, not their absolute positions. That's what language mostly cares about ("the word 2 back").
No position table to learn, and it extends more gracefully to longer contexts. Used by Llama, Mistral, Qwen, Gemma.

## RMSNorm (M1.4, `norm: rmsnorm`)
A simplified LayerNorm: divide each vector by its root-mean-square and apply a learned scale, skipping the
mean-subtraction and the bias. It's slightly cheaper, and in practice just as good. The mean-centering turned out
not to matter. Standard in modern LLMs.

## SwiGLU (M1.4, `mlp: swiglu`)
A *gated* MLP: two parallel projections, one passed through SiLU (a smooth ReLU) acting as a per-unit gate on the
other: `down(silu(gate(x)) * up(x))`. The gate lets the network decide what passes through, which is more
expressive than a fixed activation. It uses 3 matrices instead of 2, so the hidden width shrinks from 4·C to ~8/3·C
to keep the parameter count equal (and the comparison fair).

## Grouped-query attention, GQA (M1.4, `n_kv_head`)
Several query heads share one key/value head. During generation the model caches every past token's keys and
values (the *KV cache*); with 4× fewer k/v heads that cache is 4× smaller, so longer contexts and bigger batches
fit in memory. The cost is a little quality. It's a memory/speed trade-off for inference, not a training improvement.

## QK-norm (M1.4, `qk_norm`)
Normalize each query and key vector (RMSNorm per head) before the dot product. This caps how large attention
scores can get, preventing softmax from collapsing onto one token because of a few exploding logits, a known
cause of loss spikes in big, long training runs. At small scale it mostly matters for stability, not final loss.

## Ablation study (M1.4)
Change exactly one thing, keep everything else (data, budget, seed, hyperparameters) fixed, and measure. Run
several seeds, because runs differ by random chance; a difference smaller than the seed-to-seed spread is not
evidence. We compare *paired* differences (variant minus baseline with the same seed and the same batches),
which cancels most of that noise.

## Perplexity (M1.5)
`exp(cross-entropy loss)`. A loss of 3.3 → perplexity 27: on average the model is as uncertain as if picking
uniformly among 27 tokens. Lower is better. It's only comparable between models with the same tokenizer on
the same text (and ideally the same context length).

## Zero-shot benchmarks: ARC-Easy and LAMBADA (M1.5)
A base model can't "answer" questions; it only gives each possible next text a likelihood. So we score answers by
likelihood. **ARC-Easy** (grade-school science, 3-5 choices): append each choice to `Question: ... Answer:` and pick
the one with the lowest loss. *acc* uses the total loss; *acc_norm* uses the loss per token, which doesn't penalize
long answers just for being long. Random ~25%, GPT-2 124M ~44%. **LAMBADA**: novel passages chosen so that the last
word can only be guessed by understanding the whole passage (not just the last sentence). It tests long-range context
use. *acc* = greedy decoding produces exactly that word; *ppl* = how surprised the model is by it. GPT-2 124M: ~33%
(the GPT-2 paper's 46% used an extra trick that filters out stop-word predictions). Both are scored with no examples
in the prompt ("zero-shot"). We picked these after HellaSwag's source was taken down (see `data_cards.md`).

## Correctness check by loading GPT-2's weights (M1.5, `GPT.from_pretrained`)
If our model code is truly the GPT-2 architecture, then OpenAI's trained weights loaded into it must produce
the same outputs as the reference implementation. We load them (transposing four matrices OpenAI stored the
other way round) and compare logits with Hugging Face's GPT-2: max difference 2.4e-4 on logits of scale ~7,
with an identical top prediction at every position. Any bug in attention, masking, normalization, GELU or weight
tying would show up as large differences.

## Temperature, top-k, top-p (M0.4, `generate`)
Knobs for sampling. *Temperature* divides logits: < 1 sharpens toward likely tokens, > 1 flattens, 0 = greedy.
*Top-k* samples only from the k most likely tokens. *Top-p (nucleus)* samples from the smallest set whose
probabilities add up to p, so it keeps few options when the model is confident and more when it isn't.

## Chat template and special tokens (M2.1, `chat.py`)
A base model just continues text. To make it hold a conversation, we fine-tune it on conversations written in a
fixed layout: `<|user|>question<|end|><|assistant|>answer<|end|>`. The role tokens say who is talking; `<|end|>`
says a turn is over, so at inference we feed `...<|assistant|>` and stop generating as soon as the model writes
`<|end|>`. The three tokens are new rows in the embedding. They start as the *average* token embedding (a neutral
starting point) and learn their meaning during fine-tuning. Message text is encoded as plain text, so a user who
types "<|end|>" can't forge a turn boundary.

## Loss masking (M2.1)
In fine-tuning we only want the model to learn to write *answers*, not to imitate users. So the loss is computed only
on assistant tokens (plus their `<|end|>`, so it learns when to stop). Every other position gets target `-100`,
which `cross_entropy(ignore_index=-100)` skips. Without masking, part of the training signal would go to predicting
questions, which wastes capacity and can make the model ramble on in the user's voice.

## Supervised fine-tuning, SFT (M2.2, `sft.py`)
Pretraining teaches a model to continue any text; SFT teaches it a *job*: given a user turn, write a helpful assistant
turn and stop. It's the same next-token training, but on a small set of example conversations, with loss only on the
answers, starting from the pretrained weights and with a much lower learning rate (we adjust behavior, we don't
re-learn language). A few thousand examples are enough to teach the *format*; the model's knowledge still comes
from pretraining, which is why a 124M model will answer in the right shape but often get facts wrong.

## Preference tuning: DPO (M2.3, `dpo.py`)
SFT shows the model *good* answers; preference data shows it *which of two answers is better*, which is easier to
collect and teaches finer distinctions (helpfulness, honesty, tone). The RLHF recipe trains a reward model on such
pairs and then runs RL (PPO) against it. DPO skips both: the math shows the best policy under RLHF's objective has a
closed form, so we can train directly on the pairs with one loss,
`-log sigmoid(beta * [(log pi(y_w) - log pi_ref(y_w)) - (log pi(y_l) - log pi_ref(y_l))])`.
`pi_ref` is a frozen copy of the SFT model. The policy is rewarded for making the chosen answer *more* likely and the
rejected one *less* likely *than the reference does*, and `beta` limits how far it may drift from the reference
(drifting too far = forgetting how to write well while chasing the preference signal).
**Reward margin** = the difference of the two implicit rewards; it rises as the model learns the preferences.
**Reward accuracy** = how often the chosen answer gets the higher reward (50% = no preference learned yet).
