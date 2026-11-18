"""M2.2 — Supervised fine-tuning (SFT): turn a base model into an assistant.

Run:  python scripts/prepare_sft_data.py                                    (Dolly-15k -> data/sft/)
      python -m minillm.sft configs/sft.yaml                                 (GPU; base = OpenAI GPT-2 124M)
      python -m minillm.sft configs/sft.yaml --init_from=checkpoints/gpt2_124m/ckpt.pt   (our own base)

Same recipe as pretraining (AdamW, warmup + cosine, gradient clipping), with three differences:
  - data: whole conversations, padded into batches; the loss counts only assistant tokens (chat.py masking)
  - we start from pretrained weights with a ~10x lower LR: nudge the model into the chat format without
    overwriting what it learned in pretraining
  - eval: masked loss on held-out conversations, plus answers to fixed prompts and how often the model
    ends its turn properly (emits <|end|>) instead of rambling until the token limit
Saves out_dir/ckpt.pt (config has stage="sft"); chat with it via `python -m minillm.app --ckpt=...`.
"""

import dataclasses
import json
import random
from contextlib import nullcontext
from pathlib import Path

import torch

from minillm.chat import encode_chat, get_chat_tokenizer, load_chat_model, reply, to_training_pair
from minillm.train import configure_optimizer, get_lr, pick_dtype
from minillm.utils import get_device, get_logger, load_config, save_checkpoint, set_seed

SAMPLE_PROMPTS = [
    "What is the capital of France?",
    "Give me three tips for staying healthy.",
    "Write a short poem about the ocean.",
    "Explain what a computer is to a five-year-old.",
]


def load_pairs(path, enc, max_len):
    """jsonl conversations -> list of (x, y) pairs; conversations longer than max_len tokens are skipped."""
    pairs, skipped = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            ids, mask = encode_chat(enc, json.loads(line)["messages"])
            if len(ids) - 1 > max_len:
                skipped += 1
                continue
            pairs.append(to_training_pair(ids, mask))
    return pairs, skipped


def collate(pairs, device):
    """Pad (x, y) pairs to the longest one. Padding goes at the END (x = 0, y = -100): with a causal mask, real
    tokens never attend to later positions, so the padding changes nothing except the tensor shape."""
    L = max(len(x) for x, _ in pairs)
    X = torch.zeros(len(pairs), L, dtype=torch.long)
    Y = torch.full((len(pairs), L), -100)
    for i, (x, y) in enumerate(pairs):
        X[i, : len(x)] = torch.tensor(x)
        Y[i, : len(y)] = torch.tensor(y)
    return X.to(device), Y.to(device)


def log_samples(model, enc, cfg, log):
    """Answer SAMPLE_PROMPTS (fixed seed: changes between evals come from the weights, not sampling luck), log
    them, and return the fraction of answers the model ended properly with <|end|>."""
    torch.manual_seed(cfg["seed"])
    model.eval()
    answers = [reply(model, enc, [{"role": "user", "content": p}], cfg["sample_len"]) for p in SAMPLE_PROMPTS]
    model.train()
    for p, (a, e) in zip(SAMPLE_PROMPTS, answers):
        log.info(f"  USER: {p}\n  ASSISTANT: {a}{'' if e else '  [no <|end|>, hit the token limit]'}")
    return sum(e for _, e in answers) / len(answers)


@torch.no_grad()
def masked_loss(model, pairs, batch_size, device, ctx):
    """Mean loss per assistant token over all pairs (exact, not a batch-of-batches average)."""
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(pairs), batch_size):
        x, y = collate(pairs[i : i + batch_size], device)
        with ctx:
            loss = model(x, y)[1]
        n = (y != -100).sum().item()
        total, count = total + loss.item() * n, count + n
    model.train()
    return total / count


def main(argv=None):
    cfg = load_config(argv)
    device = get_device() if cfg["device"] == "auto" else cfg["device"]
    device_type = "cuda" if device.startswith("cuda") else device
    set_seed(cfg["seed"])
    out_dir = Path(cfg["out_dir"])
    log = get_logger(out_dir / "sft.log")
    if device_type == "cuda":
        torch.set_float32_matmul_precision("high")
    dtype = pick_dtype(cfg["dtype"], device_type)
    ctx = torch.autocast(device_type=device_type, dtype=dtype) if dtype != torch.float32 else nullcontext()
    scaler = torch.amp.GradScaler(device_type, enabled=(dtype == torch.float16))

    enc = get_chat_tokenizer()
    model, stage = load_chat_model(cfg["init_from"], device)
    assert stage == "base", f"init_from is already a {stage} model; SFT starts from a base model"
    max_len = min(cfg["max_len"], model.cfg.block_size)  # can't train on more tokens than the model's context
    train, skipped = load_pairs(Path(cfg["data_dir"]) / "train.jsonl", enc, max_len)
    val, _ = load_pairs(Path(cfg["data_dir"]) / "val.jsonl", enc, max_len)
    val = val[: cfg["eval_examples"]] if cfg["eval_examples"] else val
    model.train()
    opt = configure_optimizer(model, cfg, device_type)
    bs, accum = cfg["batch_size"], cfg["grad_accum_steps"]
    n_tok = sum(sum(t != -100 for t in y) for _, y in train)
    log.info(f"base {cfg['init_from']} ({model.num_params():,} params) | train {len(train):,} conversations "
             f"({skipped} longer than {max_len} skipped, {n_tok:,} assistant tokens) | val {len(val)} | "
             f"{bs * accum} conversations/step, {cfg['max_iters']} steps = "
             f"{cfg['max_iters'] * bs * accum / len(train):.2f} epochs | {device} {dtype}")

    order, pos, epoch = list(range(len(train))), len(train), 0
    rng = random.Random(cfg["seed"])

    def next_batch():
        nonlocal pos, epoch
        if pos + bs > len(order):  # new epoch: reshuffle
            rng.shuffle(order)
            pos, epoch = 0, epoch + 1
        pos += bs
        return collate([train[i] for i in order[pos - bs : pos]], device)

    def evaluate(step):
        loss = masked_loss(model, val, bs, device, ctx)
        log.info(f"step {step:5d} | EVAL val loss {loss:.4f}")
        log.info(f"step {step:5d} | ended turn with <|end|>: {log_samples(model, enc, cfg, log):.0%}")
        return loss

    val_loss = evaluate(0)
    loss_acc = 0.0
    for step in range(cfg["max_iters"]):
        lr = get_lr(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        for _ in range(accum):
            x, y = next_batch()
            with ctx:
                loss = model(x, y)[1] / accum
            loss_acc += loss.item()
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

        done = step + 1
        if done % cfg["log_interval"] == 0:
            log.info(f"step {done:5d} | epoch {epoch} | loss {loss_acc / cfg['log_interval']:.4f} | lr {lr:.2e} | "
                     f"norm {norm:.2f}")
            loss_acc = 0.0
        if done % cfg["eval_interval"] == 0 or done == cfg["max_iters"]:
            val_loss = evaluate(done)
            config = {**cfg, **dataclasses.asdict(model.cfg), "stage": "sft", "tokenizer": "gpt2"}
            save_checkpoint(out_dir / "ckpt.pt", {"model": model.state_dict(), "config": config, "step": done,
                                                  "val_loss": val_loss})
            log.info(f"saved {out_dir / 'ckpt.pt'}")
    return val_loss


if __name__ == "__main__":
    main()
