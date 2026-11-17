"""M0.5 — Pretraining loop.

Run:  python -m minillm.train configs/tiny_test.yaml                 (CPU, a few minutes)
      python -m minillm.train configs/char_shakespeare.yaml          (GPU, ~10M-param char model)
      python -m minillm.train configs/tiny_test.yaml --max_iters=100 --resume=True

Each optimizer step:
  1. set the learning rate from the warmup + cosine schedule
  2. for each of `grad_accum_steps` micro-batches: forward (under autocast), loss / accum, backward
  3. clip the gradient norm, AdamW step
Every `eval_interval` steps: estimate train/val loss, print a sample, save a checkpoint (atomic).
"""

import csv
import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from minillm.data import SequentialBatches, get_batch, load_split
from minillm.model import GPT, GPTConfig
from minillm.tokenizer import load_tokenizer
from minillm.utils import (
    get_device, get_logger, get_rng_state, load_checkpoint, load_config, save_checkpoint, set_rng_state, set_seed,
)


def get_lr(step, cfg):
    """Linear warmup, then cosine decay from `lr` down to `min_lr` at `lr_decay_iters`.

    Warmup: at step 0 the weights are random and gradients are large and noisy; Adam's running statistics
    are also empty. Starting with a tiny LR and ramping up avoids an early blow-up.
    Cosine decay: big steps early to make fast progress, then progressively smaller steps so the model can
    settle into a good minimum instead of bouncing around it.
    """
    warmup, decay_iters, lr, min_lr = cfg["warmup_iters"], cfg["lr_decay_iters"], cfg["lr"], cfg["min_lr"]
    if step < warmup:
        return lr * (step + 1) / warmup
    if step >= decay_iters:
        return min_lr
    progress = (step - warmup) / (decay_iters - warmup)  # 0 -> 1
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (lr - min_lr)


def configure_optimizer(model, cfg, device):
    """AdamW with weight decay on 2D weight matrices only.

    Weight decay pulls weights toward 0 each step (a regularizer: prefer simpler solutions). It makes sense
    for matmul/embedding weights, but not for biases and LayerNorm gains (1D), which just shift/scale.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [
        {"params": [p for p in params if p.dim() >= 2], "weight_decay": cfg["weight_decay"]},
        {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups, lr=cfg["lr"], betas=(cfg["beta1"], cfg["beta2"]), fused=(device == "cuda")
    )


def pick_dtype(name, device):
    """Mixed precision: run matmuls in 16-bit where the hardware supports it (2-8x faster, half the memory).

    bf16 (Ampere+ GPUs, e.g. A100/L4/RTX30xx): same range as fp32, no extra tricks needed.
    fp16 (older GPUs, e.g. Colab/Kaggle T4): smaller range, so tiny gradients can underflow to 0 ->
    needs a GradScaler (multiply the loss up before backward, divide gradients back down after).
    CPU/MPS: plain fp32.
    """
    if name != "auto":
        return getattr(torch, name)
    if device != "cuda":
        return torch.float32
    # Check native support (compute capability >= 8); is_bf16_supported() also counts slow emulation.
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


@torch.no_grad()
def estimate_loss(model, splits, batch_size, block_size, eval_iters, device, ctx=nullcontext()):
    """Average loss over `eval_iters` random batches per split — one batch alone is too noisy to compare runs."""
    model.eval()
    out = {}
    for name, data in splits.items():
        total = 0.0
        for _ in range(eval_iters):
            x, y = get_batch(data, batch_size, block_size, device)
            with ctx:
                total += model(x, y)[1].item()
        out[name] = total / eval_iters
    model.train()
    return out


def main(argv=None):
    cfg = load_config(argv)
    set_seed(cfg["seed"])
    device = get_device() if cfg["device"] == "auto" else cfg["device"]
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger(out_dir / "train.log")
    ckpt_path = out_dir / "ckpt.pt"

    dtype = pick_dtype(cfg["dtype"], device)
    ctx = torch.autocast(device_type=device, dtype=dtype) if dtype != torch.float32 else nullcontext()
    scaler = torch.amp.GradScaler(device, enabled=(dtype == torch.float16))

    splits = {s: load_split(cfg["data_dir"], s) for s in ("train", "val")}
    tok = load_tokenizer(cfg["tokenizer"], cfg["data_dir"])
    model = GPT(GPTConfig.from_dict(cfg)).to(device)
    opt = configure_optimizer(model, cfg, device)

    bs, T, accum = cfg["batch_size"], cfg["block_size"], cfg["grad_accum_steps"]
    loader = SequentialBatches(splits["train"], bs, T) if cfg["data_order"] == "sequential" else None

    def next_train_batch():
        return loader.next(device) if loader else get_batch(splits["train"], bs, T, device)

    start_step = 0
    if cfg["resume"] and ckpt_path.exists():
        ck = load_checkpoint(ckpt_path)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        set_rng_state(ck["rng"])
        if loader:
            loader.load_state(ck["loader"])
        start_step = ck["step"]
        log.info(f"resumed from {ckpt_path} at step {start_step}")
    elif cfg["resume"]:
        log.info(f"resume=True but no checkpoint at {ckpt_path}; starting fresh")

    tokens_per_step = bs * T * accum
    log.info(f"model {model.num_params():,} params | device {device} | dtype {dtype} | "
             f"{tokens_per_step:,} tokens/step | steps {start_step}->{cfg['max_iters']}")

    # CSV log: one row per train-log interval and per eval. Appends when resuming.
    csv_path = out_dir / "log.csv"
    fields = ["step", "kind", "train_loss", "val_loss", "lr", "grad_norm", "tokens_per_sec"]
    append = start_step > 0 and csv_path.exists()
    csv_file = open(csv_path, "a" if append else "w", newline="", encoding="utf-8")
    csv_log = csv.DictWriter(csv_file, fields)
    if not append:
        csv_log.writeheader()
    wandb = None
    if cfg["wandb"]:
        import wandb

        wandb.init(project=cfg["wandb_project"], config=cfg, resume="allow")

    def record(row):
        csv_log.writerow(row)
        csv_file.flush()
        if wandb:
            wandb.log({k: v for k, v in row.items() if k not in ("step", "kind") and v != ""}, step=row["step"])

    sample_start = torch.tensor([tok.encode("\n")], dtype=torch.long, device=device)

    def evaluate(step):
        losses = estimate_loss(model, splits, bs, T, cfg["eval_iters"], device, ctx)
        log.info(f"step {step:6d} | EVAL train {losses['train']:.4f} | val {losses['val']:.4f}")
        record(dict(step=step, kind="eval", train_loss=losses["train"], val_loss=losses["val"],
                    lr="", grad_norm="", tokens_per_sec=""))
        if cfg["sample_len"]:
            model.eval()
            with ctx:
                ids = model.generate(sample_start, cfg["sample_len"], temperature=0.8, top_k=200)
            model.train()
            log.info("sample:\n" + tok.decode(ids[0].tolist()))
        return losses

    losses = evaluate(0) if start_step == 0 else None
    t_last = time.time()
    for step in range(start_step, cfg["max_iters"]):
        lr = get_lr(step, cfg)
        for group in opt.param_groups:
            group["lr"] = lr

        loss_accum = torch.zeros((), device=device)
        for _ in range(accum):
            x, y = next_train_batch()
            with ctx:
                _, loss = model(x, y)
            # Gradient accumulation: gradients from `accum` micro-batches add up in .grad, so dividing each
            # loss by `accum` makes the sum equal the gradient of one big batch of size bs*accum.
            # Lets a small GPU train with a large effective batch.
            loss = loss / accum
            loss_accum += loss.detach()
            scaler.scale(loss).backward()

        scaler.unscale_(opt)  # back to true gradient scale before clipping (no-op unless fp16)
        # Gradient clipping: if the total gradient norm exceeds grad_clip, scale it down to grad_clip.
        # Protects against a rare bad batch producing a huge update that wrecks the model.
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

        done = step + 1
        if done % cfg["log_interval"] == 0:
            loss_val = loss_accum.item()  # .item() waits for the GPU, so timing below is honest
            elapsed = time.time() - t_last
            tps = tokens_per_step * cfg["log_interval"] / elapsed
            log.info(f"step {done:6d} | loss {loss_val:.4f} | lr {lr:.2e} | norm {grad_norm:.2f} | "
                     f"{elapsed / cfg['log_interval'] * 1000:.0f} ms/step | {tps:,.0f} tok/s")
            record(dict(step=done, kind="train", train_loss=loss_val, val_loss="", lr=lr,
                        grad_norm=grad_norm.item(), tokens_per_sec=tps))
            t_last = time.time()

        if done % cfg["eval_interval"] == 0 or done == cfg["max_iters"]:
            losses = evaluate(done)
            # Saved AFTER eval + sampling, so the stored RNG state is exactly what the next step would use.
            save_checkpoint(ckpt_path, {
                "model": model.state_dict(), "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
                "step": done, "config": cfg, "rng": get_rng_state(), "val_loss": losses["val"],
                "loader": loader.state() if loader else None,
            })
            log.info(f"saved {ckpt_path}")
            t_last = time.time()  # don't count eval time in tokens/sec

    csv_file.close()
    if wandb:
        wandb.finish()
    return losses


if __name__ == "__main__":
    main()
