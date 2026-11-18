"""M2.2 — Download Dolly-15k and write chat-format train/val files: data/sft/{train,val}.jsonl.

Run:  python scripts/prepare_sft_data.py          (13 MB download, a few seconds)

Dolly-15k (Databricks, CC BY-SA 3.0): ~15k instruction/answer pairs written by people (not by another model),
in 8 categories (open QA, brainstorming, summarization, ...). Some come with a reference passage ("context"),
which we put after the instruction in the user turn. Each line of the output is {"messages": [...], "category": ...}.
Exact-duplicate prompts are dropped *before* the split, so no question appears in both train and val.
"""

import argparse
import json
import random
import statistics
from collections import Counter
from pathlib import Path

from datasets import load_dataset

from minillm.chat import encode_chat, get_chat_tokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="data/sft")
    p.add_argument("--val_frac", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    seen, convos = set(), []
    for ex in load_dataset("databricks/databricks-dolly-15k", split="train"):
        context = ex["context"].strip()
        user = ex["instruction"].strip() + (f"\n\n{context}" if context else "")
        answer = ex["response"].strip()
        if not user or not answer or user.lower() in seen:
            continue
        seen.add(user.lower())
        convos.append({"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": answer}],
                       "category": ex["category"]})

    random.Random(args.seed).shuffle(convos)
    n_val = int(len(convos) * args.val_frac)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("val", convos[:n_val]), ("train", convos[n_val:])):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

    enc = get_chat_tokenizer()
    lens = sorted(len(encode_chat(enc, c["messages"])[0]) for c in convos)
    print(f"{len(convos):,} conversations ({len(seen):,} unique prompts) -> train {len(convos) - n_val:,} / val {n_val:,}")
    print(f"tokens per conversation: mean {statistics.mean(lens):.0f} | median {lens[len(lens) // 2]} | "
          f"p95 {lens[int(len(lens) * 0.95)]} | max {lens[-1]} | <=512: {sum(n <= 512 for n in lens) / len(lens):.1%}")
    print("categories:", dict(Counter(c["category"] for c in convos).most_common()))
    for c in convos[:2]:
        print("\n--- sample:", json.dumps(c, ensure_ascii=False)[:600])


if __name__ == "__main__":
    main()
