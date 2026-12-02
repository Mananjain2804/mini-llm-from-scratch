"""M1.2 — Stream FineWeb-Edu, tokenize with GPT-2 BPE, write uint16 token shards.

Run (test size first!):
  python scripts/prepare_fineweb.py --num_tokens 50_000_000           # ~55M tokens, ~110 MB on disk
  python scripts/prepare_fineweb.py --num_tokens 10_000_000_000       # full sample-10BT: ~20 GB on disk
  python scripts/prepare_fineweb.py --skip_tokens 2_500_000_000 --num_tokens 5_100_000_000   # the next 5.1B, unseen
  python scripts/prepare_fineweb.py --dataset emozilla/pg19 --subset "" --val_tokens 0 --num_tokens 50_000_000
                                    # any dataset with a `text` column (here: PG-19 books); no val shard
  python scripts/prepare_fineweb.py --num_tokens 8_000_000_000 --mix \
      "HuggingFaceFW/fineweb-edu:data/CC-MAIN-2023-50/train-0000?-of-00030.parquet:0.85" \
      emozilla/pg19::0.075:200_000_000 HuggingFaceTB/cosmopedia:stories:0.075:200_000_000
                                    # several datasets mixed by token share (the 253M's continuation, part 1 of 3)

Output (--out_dir, default data/fineweb_edu/, gitignored):
  val_000000.bin                 the first `--val_tokens` tokens of the stream (held out)
  train_000000.bin, ...          `--shard_size` tokens each, until `--num_tokens` train tokens
  meta.json                      tokenizer + per-shard stats

Each document is prefixed with GPT-2's <|endoftext|> token (50256), so the model learns where one document
ends and an unrelated one begins. A document that overflows a shard is cut off at the shard end (its
remainder is dropped), so no document is ever split between val and train.
`--skip_tokens N` reads the first N train tokens exactly as a run with `--num_tokens N` would (same `--shard_size`),
writes nothing for them, and starts the train shards at the next document: data a smaller model never saw. The val
shard is the same in every run.

`--mix DATASET:SUBSET:WEIGHT[:SKIP] ...` fills the train shards with documents interleaved from several datasets: the
next document always comes from the source furthest behind its WEIGHT (share of tokens), so every shard holds the
same mix and a sequential run reads it evenly. SUBSET is a config name, or (if it contains "/") a glob of parquet
files in the dataset repo, so the parts of a mix too big for one machine each read their own files. SKIP: tokens
of that source that earlier runs used (dropped as whole documents). The val shard still comes from --dataset/--subset,
and its documents are kept out of the mix (a crawl dump contains some of sample-10BT's).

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


def doc_tokens(ds, enc, batch_docs, threads, exclude=()):
    """Yield (text, tokens) per document, tokens = [<|endoftext|>, ...tokens of the text...]. Texts in `exclude` are
    left out."""
    eot = enc.eot_token
    for batch in ds.iter(batch_size=batch_docs):
        texts = [t for t in batch["text"] if t not in exclude]
        for text, toks in zip(texts, enc.encode_ordinary_batch(texts, num_threads=threads)):
            yield text, [eot] + toks


def drop(stream, n):
    """Skip whole documents until `n` tokens are gone: the part of a source that earlier runs already used."""
    # ponytail: whole documents, not those runs' shard cuts, so up to one document per earlier shard boundary repeats
    while n > 0:
        n -= len(next(stream)[1])
    return stream


def mix(streams, weights, counts):
    """Interleave document streams by token share: the next document always comes from the source furthest behind
    its weight (fewest tokens / weight). Deterministic. `counts` (a list, filled in place) gets each source's tokens.
    Stops when any source runs out."""
    counts[:] = [0] * len(streams)
    while True:
        i = min(range(len(streams)), key=lambda j: counts[j] / weights[j])
        doc = next(streams[i], None)
        if doc is None:
            return
        counts[i] += len(doc[1])
        yield doc


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--num_tokens", type=int, default=50_000_000, help="train tokens to write")
    p.add_argument("--val_tokens", type=int, default=10_000_000)
    p.add_argument("--skip_tokens", type=int, default=0,
                   help="train tokens already used by an earlier run (same --shard_size as that run): read, not written")
    p.add_argument("--shard_size", type=int, default=100_000_000)
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--subset", default="sample-10BT")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT, help="e.g. a Google Drive folder on Colab")
    p.add_argument("--mix", nargs="+", metavar="DATASET:SUBSET:WEIGHT[:SKIP]",
                   help="train shards from several datasets, mixed by token share (see above)")
    args = p.parse_args()
    OUT = args.out_dir

    OUT.mkdir(parents=True, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")
    assert enc.n_vocab < 2**16, "token IDs must fit in uint16"

    def docs(dataset, subset, exclude=()):
        files = {"data_files": subset} if "/" in subset else {"name": subset or None}
        ds = load_dataset(dataset, split="train", streaming=True, **files)
        return doc_tokens(ds, enc, batch_docs=256, threads=args.threads, exclude=exclude)

    stats, n_docs, t0 = [], 0, time.time()
    bar = tqdm(total=args.val_tokens + args.skip_tokens + args.num_tokens, unit="tok", unit_scale=True)

    def write(stream, split, idx, size, keep=None):
        """Fill one shard from the stream and save it (not a skip shard). False if the stream ran out first."""
        nonlocal n_docs
        buf, fill = np.empty(size, dtype=np.uint16), 0
        for text, toks in stream:
            n_docs += 1
            if keep is not None:
                keep.add(text)
            take = min(len(toks), size - fill)
            buf[fill : fill + take] = toks[:take]
            fill += take
            bar.update(take)
            if fill == size:
                break  # shard full; rest of this document is dropped
        path = OUT / f"{split}_{idx:06d}.bin"
        if split != "skip":
            buf[:fill].tofile(path)
            stats.append({"file": path.name, "tokens": fill})
        if fill < size:
            print(f"\ndataset exhausted early in {path.name}")
        return fill == size

    stream, val_texts, mixed = docs(args.dataset, args.subset), set(), []
    if args.val_tokens:
        write(stream, "val", 0, args.val_tokens, keep=val_texts)
    if args.mix:
        sources = [(s.split(":") + ["0"])[:4] for s in args.mix]
        for d, sub, _, skip in sources:
            print(f"{d} {sub}: skipping {int(skip):,} tokens", flush=True)
        stream = mix([drop(docs(d, sub, exclude=val_texts), int(skip)) for d, sub, _, skip in sources],
                     [float(w) for _, _, w, _ in sources], mixed)

    def shards(split, n):
        return [(split, i, min(args.shard_size, n - i * args.shard_size)) for i in range(-(-n // args.shard_size))]

    for split, idx, size in shards("skip", args.skip_tokens) + shards("train", args.num_tokens):
        if not write(stream, split, idx, size):
            break
    bar.close()

    total = sum(s["tokens"] for s in stats)
    meta = {"tokenizer": "gpt2", "vocab_size": enc.n_vocab, "eot_token": enc.eot_token,
            "dataset": args.dataset, "subset": args.subset, "num_docs": n_docs, "total_tokens": total,
            "skip_tokens": args.skip_tokens, "mix": args.mix, "mix_tokens": mixed,
            "shards": stats}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    print(f"\ndone in {time.time() - t0:.0f}s -> {OUT}")
    print(f"documents read: {n_docs:,} | tokens written: {total:,} | avg tokens/doc: {(total + args.skip_tokens) / n_docs:,.0f}")
    for s in stats:
        print(f"  {s['file']}: {s['tokens']:,} tokens ({s['tokens'] * 2 / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
    # ponytail: hard exit. The streaming reader still has a prefetch download in flight when main() returns; on Kaggle
    # that kept the process alive for hours after the data was written. Everything is on disk (meta.json last) by now.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
