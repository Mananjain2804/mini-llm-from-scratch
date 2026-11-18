"""M2.3 — Download UltraFeedback (binarized) and write preference pairs: data/dpo/{train,val}.jsonl.

Run:  python scripts/prepare_dpo_data.py                  (~233 MB download: train_prefs + test_prefs only)
      python scripts/prepare_dpo_data.py --max_len 1024    (GPU: keep longer pairs)

HuggingFaceH4/ultrafeedback_binarized (MIT): prompts from many public sources, each answered by several models
and rated by GPT-4. "chosen" = the highest-rated answer, "rejected" = a lower-rated one. We keep single-turn
pairs whose chosen score is strictly higher and where both conversations fit in --max_len tokens (a 124M model
on a CPU can't afford long ones). val = test_prefs; train prompts that also appear in val are dropped.
"""

import argparse
import json
from pathlib import Path

from datasets import load_dataset

from minillm.chat import encode_chat, get_chat_tokenizer

REPO = "HuggingFaceH4/ultrafeedback_binarized"


def pairs(split, enc, max_len):
    ds = load_dataset(REPO, split=split, data_files={split: f"data/{split}-00000-of-00001.parquet"})
    for ex in ds:
        c, r = ex["chosen"], ex["rejected"]
        if len(c) != 2 or len(r) != 2 or c[1]["role"] != "assistant" or r[1]["role"] != "assistant":
            continue
        prompt, chosen, rejected = ex["prompt"].strip(), c[1]["content"].strip(), r[1]["content"].strip()
        if not prompt or not chosen or not rejected or chosen == rejected or ex["score_chosen"] <= ex["score_rejected"]:
            continue
        n = max(len(encode_chat(enc, [{"role": "user", "content": prompt}, {"role": "assistant", "content": a}])[0])
                for a in (chosen, rejected))
        if n <= max_len:
            yield dict(prompt=prompt, chosen=chosen, rejected=rejected,
                       score_chosen=ex["score_chosen"], score_rejected=ex["score_rejected"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="data/dpo")
    p.add_argument("--max_len", type=int, default=512)
    args = p.parse_args()

    enc = get_chat_tokenizer()
    val = list(pairs("test_prefs", enc, args.max_len))
    val_prompts = {v["prompt"].lower() for v in val}
    train = [t for t in pairs("train_prefs", enc, args.max_len) if t["prompt"].lower() not in val_prompts]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("val", val)):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"pairs with both sides <= {args.max_len} tokens: train {len(train):,} / val {len(val):,}")
    for r in train[:2]:
        print("\n--- sample:", json.dumps(r, ensure_ascii=False)[:700])


if __name__ == "__main__":
    main()
