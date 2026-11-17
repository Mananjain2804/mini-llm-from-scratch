"""M1.5 — Evaluate base models: FineWeb-Edu val loss, perplexity, HellaSwag accuracy.

Run:  python -m minillm.eval --models gpt2 checkpoints/gpt2_124m/ckpt.pt
      python -m minillm.eval --models gpt2 --hellaswag 500          (first 500 HellaSwag examples: quicker)

`gpt2` / `gpt2-medium` / ... = OpenAI's released weights loaded into OUR GPT class (model.from_pretrained);
anything else is a path to one of our checkpoints (must use the gpt2 tokenizer).
Prints a markdown results table.

Metrics
  val loss     average next-token cross-entropy on the first --val_tokens tokens of FineWeb-Edu val,
               read sequentially in non-overlapping windows of the model's context length (deterministic).
  perplexity   exp(val loss): "the model is as unsure as if choosing uniformly among this many tokens".
  HellaSwag    10,042 multiple-choice sentence completions (pick the right 1 of 4 endings). A base model
               "answers" by scoring each ending's likelihood. acc_norm uses the average per-token loss so long
               endings aren't penalized. Random = 25%. GPT-2 124M ~ 29-30%, GPT-3 175B ~ 79%, humans ~ 95%.
               DATA SOURCE ISSUE (2026-11-18): the official file (github.com/rowanz/hellaswag) was removed by a
               wikiHow DMCA notice (github/dmca 2026-09-14). We don't auto-download it; put a copy you're
               cleared to use at data/hellaswag/hellaswag_val.jsonl (see docs/data_cards.md).
"""

import argparse
import json
import math
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from minillm.data import load_split
from minillm.model import GPT, GPTConfig
from minillm.utils import get_device, load_checkpoint


def load_model(spec, device):
    if spec.startswith("gpt2"):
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
def hellaswag(model, enc, path, limit, device, ctx):
    """Returns (acc, acc_norm, n). Each ending is scored by the model's loss on the ending tokens only."""
    correct = correct_norm = n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if limit and n >= limit:
                break
            ex = json.loads(line)
            ctx_ids = enc.encode(ex["ctx"])
            rows = [ctx_ids + enc.encode(" " + e) for e in ex["endings"]]  # GPT-2 words start with a space
            T = max(len(r) for r in rows)
            tokens = torch.zeros(4, T, dtype=torch.long)
            mask = torch.zeros(4, T)  # 1 where the token belongs to the ending
            for i, r in enumerate(rows):
                tokens[i, : len(r)] = torch.tensor(r)
                mask[i, len(ctx_ids) : len(r)] = 1
            tokens, mask = tokens.to(device), mask.to(device)
            with ctx:
                logits = model(tokens)[0].float()
            # Position t predicts token t+1: shift by one, then keep only the ending tokens.
            losses = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1),
                                     reduction="none").view(4, T - 1)
            m = mask[:, 1:]
            sum_loss = (losses * m).sum(1)
            label = int(ex["label"])
            correct += int(sum_loss.argmin().item() == label)
            correct_norm += int((sum_loss / m.sum(1)).argmin().item() == label)
            n += 1
    return correct / n, correct_norm / n, n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=["gpt2"])
    p.add_argument("--data_dir", default="data/fineweb_edu")
    p.add_argument("--val_tokens", type=int, default=262_144)
    p.add_argument("--hellaswag", type=int, default=0, help="number of examples; 0 = all 10,042; -1 = skip")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = get_device() if args.device == "auto" else args.device
    device_type = "cuda" if device.startswith("cuda") else device
    ctx = torch.autocast(device_type=device_type, dtype=torch.bfloat16) if device_type == "cuda" else nullcontext()
    enc = tiktoken.get_encoding("gpt2")
    hs_path = Path("data/hellaswag/hellaswag_val.jsonl")
    if args.hellaswag >= 0 and not hs_path.exists():
        raise SystemExit(f"{hs_path} not found. The official HellaSwag repo was taken down (wikiHow DMCA, "
                         "2026-09-14), so it is not auto-downloaded. See docs/data_cards.md, or pass --hellaswag -1.")

    rows = []
    for spec in args.models:
        model = load_model(spec, device)
        loss = val_loss(model, args.data_dir, args.val_tokens, device, ctx)
        acc = acc_norm = n = None
        if args.hellaswag >= 0:
            acc, acc_norm, n = hellaswag(model, enc, hs_path, args.hellaswag, device, ctx)
        rows.append((spec, model.num_params(), model.cfg.block_size, loss, acc, acc_norm, n))
        print(f"{spec}: val {loss:.4f}" + (f" | HellaSwag acc {acc:.4f} acc_norm {acc_norm:.4f} (n={n})" if n else ""),
              flush=True)

    print(f"\n| model | params | context | val loss ({args.val_tokens:,} tok) | perplexity | HellaSwag acc | acc_norm |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for spec, params, T, loss, acc, acc_norm, n in rows:
        hs = f"{acc:.4f} | {acc_norm:.4f} (n={n:,})" if n else "n/a | n/a"  # ASCII: Windows consoles mangle "—"
        print(f"| {spec} | {params:,} | {T} | {loss:.4f} | {math.exp(loss):.1f} | {hs} |")


if __name__ == "__main__":
    main()
