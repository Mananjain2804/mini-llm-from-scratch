"""M1.2 — Stream FineWeb-Edu, tokenize with GPT-2 BPE, write uint16 token shards.

Run (test size first!):
  python scripts/prepare_fineweb.py --num_tokens 50_000_000           # ~55M tokens, ~110 MB on disk
  python scripts/prepare_fineweb.py --num_tokens 10_000_000_000       # full sample-10BT: ~20 GB on disk

Output (--out_dir, default data/fineweb_edu/, gitignored):
  val_000000.bin                 the first `--val_tokens` tokens of the stream (held out)
  train_000000.bin, ...          `--shard_size` tokens each, until `--num_tokens` train tokens
  meta.json                      tokenizer + per-shard stats

Each document is prefixed with GPT-2's <|endoftext|> token (50256), so the model learns where one document
ends and an unrelated one begins. A document that overflows a shard is cut off at the shard end (its
remainder is dropped), so no document is ever split between val and train.

Streaming: `datasets` downloads the parquet files lazily while we iterate, so nothing beyond what we
consume is downloaded and we never hold the whole dataset in RAM.
Tokenization: tiktoken's `encode_ordinary_batch` runs on several threads in parallel (its Rust core
releases Python's GIL), so we get multi-core speed without multiprocessing.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "fineweb_edu"


def doc_tokens(ds, enc, batch_docs, threads):
    """Yield one token list per document: [<|endoftext|>, ...tokens of the text...]."""
    eot = enc.eot_token
    for batch in ds.iter(batch_size=batch_docs):
        for toks in enc.encode_ordinary_batch(batch["text"], num_threads=threads):
            yield [eot] + toks


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--num_tokens", type=int, default=50_000_000, help="train tokens to write")
    p.add_argument("--val_tokens", type=int, default=10_000_000)
    p.add_argument("--shard_size", type=int, default=100_000_000)
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--subset", default="sample-10BT")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT, help="e.g. a Google Drive folder on Colab")
    args = p.parse_args()
    OUT = args.out_dir

    OUT.mkdir(parents=True, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")
    assert enc.n_vocab < 2**16, "token IDs must fit in uint16"
    ds = load_dataset(args.dataset, name=args.subset, split="train", streaming=True)
    stream = doc_tokens(ds, enc, batch_docs=256, threads=args.threads)

    n_train_shards = -(-args.num_tokens // args.shard_size)  # ceil division
    plan = [("val", 0, args.val_tokens)] + [
        ("train", i, min(args.shard_size, args.num_tokens - i * args.shard_size)) for i in range(n_train_shards)
    ]
    stats, n_docs, t0 = [], 0, time.time()
    bar = tqdm(total=args.val_tokens + args.num_tokens, unit="tok", unit_scale=True)
    for split, idx, size in plan:
        buf = np.empty(size, dtype=np.uint16)
        fill = 0
        for toks in stream:
            n_docs += 1
            take = min(len(toks), size - fill)
            buf[fill : fill + take] = toks[:take]
            fill += take
            bar.update(take)
            if fill == size:
                break  # shard full; rest of this document is dropped
        path = OUT / f"{split}_{idx:06d}.bin"
        buf[:fill].tofile(path)
        stats.append({"file": path.name, "tokens": fill})
        if fill < size:
            print(f"\ndataset exhausted early in {path.name}")
            break
    bar.close()

    total = sum(s["tokens"] for s in stats)
    meta = {"tokenizer": "gpt2", "vocab_size": enc.n_vocab, "eot_token": enc.eot_token,
            "dataset": args.dataset, "subset": args.subset, "num_docs": n_docs, "total_tokens": total,
            "shards": stats}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    print(f"\ndone in {time.time() - t0:.0f}s -> {OUT}")
    print(f"documents: {n_docs:,} | tokens: {total:,} | avg tokens/doc: {total / n_docs:,.0f}")
    for s in stats:
        print(f"  {s['file']}: {s['tokens']:,} tokens ({s['tokens'] * 2 / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
    # ponytail: hard exit. The streaming reader still has a prefetch download in flight when main() returns; on Kaggle
    # that kept the process alive for hours after the data was written. Everything is on disk (meta.json last) by now.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
