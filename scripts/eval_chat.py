"""Phase 2 held-out check: answer the first 50 Dolly val prompts (never trained on) and report how often each model
ends its turn with <|end|>, echoes the prompt back, and how long its answers are.

Run:  python scripts/eval_chat.py gpt2 checkpoints/sft/ckpt.pt checkpoints/dpo/ckpt.pt   (each: 3-15 min on a CPU)
"""

import json
import statistics
import sys

import torch

from minillm.chat import get_chat_tokenizer, load_chat_model, reply

enc = get_chat_tokenizer()
prompts = [json.loads(l)["messages"][0]["content"] for l in open("data/sft/val.jsonl", encoding="utf-8")][:50]
for spec in sys.argv[1:]:
    model = load_chat_model(spec)[0].eval()
    torch.manual_seed(0)
    out = [reply(model, enc, [{"role": "user", "content": p}], 128) for p in prompts]
    ended = sum(e for _, e in out) / len(out)
    echo = sum(a.strip().lower().startswith(p.strip().lower()[:40]) for p, (a, _) in zip(prompts, out)) / len(out)
    lens = [len(enc.encode_ordinary(a)) for a, _ in out]
    print(f"{spec}: ended with <|end|> {ended:.0%} | echoes the prompt {echo:.0%} | answer tokens median "
          f"{statistics.median(lens):.0f}, mean {statistics.mean(lens):.0f}", flush=True)
    for p, (a, e) in list(zip(prompts, out))[:3]:
        print(f"  Q: {p[:100]!r}\n  A: {a[:200]!r}{'' if e else ' [cut]'}", flush=True)
