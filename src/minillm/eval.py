"""M1.5 — Evaluate base models: FineWeb-Edu val loss, perplexity, ARC-Easy and LAMBADA accuracy.

Run:  python -m minillm.eval --models gpt2 checkpoints/gpt2_124m/ckpt.pt
      python -m minillm.eval --models gpt2 --bench 500      (first 500 examples of each benchmark: quicker)

`gpt2` / `gpt2-medium` / ... = OpenAI's released weights loaded into OUR GPT class (model.from_pretrained);
`hf:<repo>` = any Hugging Face causal LM with its own tokenizer (e.g. hf:EleutherAI/pythia-160m): benchmarks always,
val loss only if its tokenizer is GPT-2's (our val shard is GPT-2 token ids), with windows capped at 1,024 like ours;
anything else is a path to one of our checkpoints (must use the gpt2 tokenizer).
Prints a markdown results table. Benchmarks download from Hugging Face on first use (~2 MB, cached).

Metrics
  val loss     average next-token cross-entropy on the first --val_tokens tokens of FineWeb-Edu val,
               read sequentially in non-overlapping windows of the model's context length (deterministic).
  perplexity   exp(val loss): "the model is as unsure as if choosing uniformly among this many tokens".
  ARC-Easy     2,376 grade-school science questions, 3-5 choices (allenai/ai2_arc, CC BY-SA 4.0). A base model
               "answers" by scoring each choice as the continuation of "Question: <q> / Answer:"; acc picks the
               lowest total loss, acc_norm the lowest per-token loss (long answers aren't penalized). Random ~25%; GPT-2 124M ~44%.
  LAMBADA      5,153 novel passages whose last word needs the whole passage to guess (EleutherAI/lambada_openai,
               the OpenAI-preprocessed test set GPT-2 was scored on). acc = greedy decoding produces exactly the
               last word; ppl = exp(mean loss of that word). GPT-2 124M ~33% / ~40 (lm-eval-harness, same setup).
  (HellaSwag was the plan's benchmark; its source was taken down by a DMCA notice, see docs/data_cards.md.)
"""

import argparse
import math
from contextlib import nullcontext

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from minillm.data import load_split
from minillm.model import GPT, GPTConfig
from minillm.train import pick_dtype
from minillm.utils import get_device, load_checkpoint


class HFModel(torch.nn.Module):
    """A Hugging Face causal LM behind our GPT's interface: model(x, y) -> (logits, loss), .cfg, .num_params(),
    plus .encode() for its own tokenizer."""

    def __init__(self, repo):
        super().__init__()
        from types import SimpleNamespace

        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.m = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32)
        self.tok = AutoTokenizer.from_pretrained(repo)
        c = self.m.config
        n_pos = getattr(c, "max_position_embeddings", None) or getattr(c, "n_positions")
        self.cfg = SimpleNamespace(block_size=min(n_pos, 1024))  # same windows as our 1024-context models

    def num_params(self):
        return sum(p.numel() for p in self.m.parameters())  # tied weights counted once, like GPT.num_params

    def encode(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    def forward(self, x, y=None):
        logits = self.m(x).logits
        loss = None if y is None else F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), ignore_index=-100)
        return logits, loss


def load_model(spec, device):
    if spec.startswith("hf:"):
        model = HFModel(spec[3:])
    elif spec.startswith("gpt2"):
        model = GPT.from_pretrained(spec)
    else:
        ck = load_checkpoint(spec)
        assert ck["config"]["tokenizer"] == "gpt2", "eval needs a GPT-2-tokenizer model"
        model = GPT(GPTConfig.from_dict(ck["config"]))
        model.load_state_dict(ck["model"])
    return model.to(device).eval()


@torch.no_grad()
def val_loss(model, data_dir, n_tokens, device, ctx, batch_size=4):
    """Mean loss over the first n_tokens of the val split, in back-to-back windows of block_size."""
    T = model.cfg.block_size
    data = np.concatenate([np.asarray(s) for s in load_split(data_dir, "val")])[: n_tokens + 1]
    n_windows = (len(data) - 1) // T
    total, count = 0.0, 0
    for start in range(0, n_windows, batch_size):
        rows = range(start, min(start + batch_size, n_windows))
        x = torch.stack([torch.from_numpy(data[r * T : r * T + T].astype(np.int64)) for r in rows]).to(device)
        y = torch.stack([torch.from_numpy(data[r * T + 1 : r * T + T + 1].astype(np.int64)) for r in rows]).to(device)
        with ctx:
            loss = model(x, y)[1]
        total += loss.item() * y.numel()
        count += y.numel()
    return total / count


@torch.no_grad()
def score_continuations(model, ctx_ids, conts, device, ctx):
    """Score each continuation (token list) after the same context, in one batch.
    Returns per continuation: (sum of its token losses, its token count, greedy decoding reproduces it exactly)."""
    T = model.cfg.block_size
    rows = [(ctx_ids + c)[-T - 1 :] for c in conts]  # keep the last T+1 tokens: inputs = row[:-1], targets = row[1:]
    L = max(len(r) for r in rows) - 1
    x = torch.zeros(len(rows), L, dtype=torch.long)
    y = torch.full((len(rows), L), -100)  # -100 = not scored (context and padding)
    for i, (r, c) in enumerate(zip(rows, conts)):
        x[i, : len(r) - 1] = torch.tensor(r[:-1])
        y[i, len(r) - 1 - len(c) : len(r) - 1] = torch.tensor(c)  # the continuation = the last len(c) targets
    x, y = x.to(device), y.to(device)
    with ctx:
        logits = model(x)[0].float()
    losses = F.cross_entropy(logits.transpose(1, 2), y, reduction="none")  # 0 where y == -100
    scored = y != -100
    greedy = ((logits.argmax(-1) == y) | ~scored).all(1)
    return losses.sum(1), scored.sum(1), greedy


def multiple_choice(model, enc, examples, device, ctx):
    """examples: iterable of (context, [choices], label). Returns (acc, acc_norm, n)."""
    correct = correct_norm = n = 0
    for context, choices, label in examples:
        conts = [enc.encode(" " + c) for c in choices]  # GPT-2 words start with a space
        loss, count, _ = score_continuations(model, enc.encode(context), conts, device, ctx)
        correct += int(loss.argmin().item() == label)
        correct_norm += int((loss / count).argmin().item() == label)
        n += 1
    return correct / n, correct_norm / n, n


def lambada(model, enc, texts, device, ctx):
    """Predict each passage's last word from the rest. Returns (acc, perplexity of the last word, n)."""
    hits, nll, n = 0, 0.0, 0
    for text in texts:
        context, word = text.rsplit(" ", 1)
        loss, _, greedy = score_continuations(model, enc.encode(context), [enc.encode(" " + word)], device, ctx)
        hits += int(greedy.item())
        nll += loss.item()
        n += 1
    return hits / n, math.exp(nll / n), n


def load_benchmarks(limit):
    """(ARC-Easy examples, LAMBADA texts) from Hugging Face. limit = first N of each, 0 = all."""
    from datasets import load_dataset

    split = f"test[:{limit}]" if limit else "test"
    arc = [(f"Question: {ex['question']}\nAnswer:", ex["choices"]["text"],
            ex["choices"]["label"].index(ex["answerKey"]))
           for ex in load_dataset("allenai/ai2_arc", "ARC-Easy", split=split)]
    lam = load_dataset("EleutherAI/lambada_openai", "default", split=split)["text"]
    return arc, lam


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=["gpt2"])
    p.add_argument("--data_dir", default="data/fineweb_edu")
    p.add_argument("--val_tokens", type=int, default=262_144)
    p.add_argument("--bench", type=int, default=0, help="examples per benchmark; 0 = all; -1 = skip benchmarks")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = get_device() if args.device == "auto" else args.device
    device_type = "cuda" if device.startswith("cuda") else device
    # fp16 on T4 (no bf16 hardware): emulated bf16 shifted GPT-2's scores (val +0.013, LAMBADA -0.016) on Kaggle
    ctx = torch.autocast(device_type=device_type, dtype=pick_dtype("auto", device_type)) if device_type == "cuda" else nullcontext()
    enc = tiktoken.get_encoding("gpt2")
    arc, lam = load_benchmarks(args.bench) if args.bench >= 0 else ([], [])

    rows = []
    probe = "The quick brown fox, 1997: naïve café résumé!\n\tDone."
    for spec in args.models:
        model = load_model(spec, device)
        menc = model if isinstance(model, HFModel) else enc
        r = dict(spec=spec, params=model.num_params(), T=model.cfg.block_size)
        if menc.encode(probe) == enc.encode(probe):  # val shard = GPT-2 ids: other tokenizers can't read it
            r["loss"] = val_loss(model, args.data_dir, args.val_tokens, device, ctx)
        if arc:
            r["arc"], r["arc_norm"], _ = multiple_choice(model, menc, arc, device, ctx)
            r["lam"], r["lam_ppl"], _ = lambada(model, menc, lam, device, ctx)
        rows.append(r)
        print(r, flush=True)

    print(f"\n| model | params | context | val loss ({args.val_tokens:,} tok) | perplexity | "
          f"ARC-Easy acc | acc_norm (n={len(arc):,}) | LAMBADA acc | LAMBADA ppl (n={len(lam):,}) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        bench = [f"{r[k]:.4f}" if k in r else "n/a" for k in ("arc", "arc_norm", "lam")]  # ASCII: no em dash
        bench.append(f"{r['lam_ppl']:.1f}" if "lam_ppl" in r else "n/a")
        val = [f"{r['loss']:.4f}", f"{math.exp(r['loss']):.1f}"] if "loss" in r else ["n/a", "n/a"]
        print(f"| {r['spec']} | {r['params']:,} | {r['T']} | " + " | ".join(val + bench) + " |")


if __name__ == "__main__":
    main()
