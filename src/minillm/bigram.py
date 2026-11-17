"""M0.3 — Bigram language model: the simplest possible LM, used as a baseline and pipeline check.

Run:  python -m minillm.bigram                      (defaults below, ~30 s on a laptop CPU)
      python -m minillm.bigram --max_iters=500      (any default can be overridden)

A bigram model predicts the next character from ONLY the current character — no wider context.
It is literally a 65x65 lookup table: row i holds the scores ("logits") for what follows char i.
If our data loading, loss and optimizer are correct, val loss falls from ln(65) ≈ 4.17 (uniform
guessing) to ≈ 2.5. Anything a real model (M0.4) achieves must beat this number.
"""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from minillm.data import get_batch, load_split
from minillm.tokenizer.char_tokenizer import CharTokenizer
from minillm.utils import get_device, get_logger, load_config, set_seed

DEFAULTS = dict(
    data_dir="data/shakespeare_char",
    batch_size=32,
    block_size=8,  # the bigram ignores context; this only sets how many pairs one window holds
    max_iters=3000,
    lr=1e-2,
    eval_interval=500,
    eval_iters=200,
    sample_len=300,
    seed=1337,
    device="auto",
)


class BigramLM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)
        # Zero init = every next char equally likely = loss exactly ln(vocab_size) at step 0.
        # "A model that knows nothing should guess uniformly" — a clean, checkable starting point.
        nn.init.zeros_(self.table.weight)

    def forward(self, idx, targets=None):
        logits = self.table(idx)  # (B, T) token IDs -> (B, T, V) scores for the next token
        loss = None
        if targets is not None:
            # cross_entropy wants (N, V) scores and (N,) targets, so flatten batch and time together.
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        """Append `max_new_tokens` sampled tokens to `idx` (B, T). Only the last token matters for a bigram."""
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -1:])
            probs = F.softmax(logits[:, -1], dim=-1)  # scores -> probabilities that sum to 1
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)  # sample, don't just take the max
        return idx


@torch.no_grad()
def estimate_loss(model, splits, batch_size, block_size, eval_iters, device):
    """Average loss over `eval_iters` random batches per split — one batch alone is too noisy to compare runs."""
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = [model(*get_batch(data, batch_size, block_size, device))[1].item() for _ in range(eval_iters)]
        out[name] = sum(losses) / len(losses)
    model.train()
    return out


def main(argv=None):
    cfg = load_config(argv, defaults=DEFAULTS)
    set_seed(cfg["seed"])
    device = get_device() if cfg["device"] == "auto" else cfg["device"]
    log = get_logger()

    splits = {s: load_split(cfg["data_dir"], s) for s in ("train", "val")}
    tok = CharTokenizer.load(Path(cfg["data_dir"]) / "meta.json")
    model = BigramLM(tok.vocab_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    log.info(f"bigram | vocab {tok.vocab_size} | params {sum(p.numel() for p in model.parameters()):,} | {device}")

    bs, T = cfg["batch_size"], cfg["block_size"]
    for step in range(cfg["max_iters"] + 1):
        if step % cfg["eval_interval"] == 0 or step == cfg["max_iters"]:
            losses = estimate_loss(model, splits, bs, T, cfg["eval_iters"], device)
            log.info(f"step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f}")
        if step == cfg["max_iters"]:
            break
        x, y = get_batch(splits["train"], bs, T, device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()  # compute d(loss)/d(every parameter)
        opt.step()  # nudge parameters downhill

    start = torch.zeros((1, 1), dtype=torch.long, device=device)  # token 0 = '\n' for Shakespeare
    log.info("sample:\n" + tok.decode(model.generate(start, cfg["sample_len"])[0].tolist()))
    return losses


if __name__ == "__main__":
    main()
