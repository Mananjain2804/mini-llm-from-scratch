"""Pretraining loop (M0.5), scaled up for GPUs in M1.3.

Run:  python -m minillm.train configs/tiny_test.yaml                 (CPU, ~1.5 min)
      python -m minillm.train configs/char_shakespeare.yaml          (GPU, ~10M-param char model)
      python -m minillm.train configs/gpt2_124m.yaml                 (GPU, GPT-2 124M on FineWeb-Edu)
      torchrun --standalone --nproc_per_node=8 -m minillm.train configs/gpt2_124m.yaml   (8 GPUs, DDP)
      ... any of the above with --resume=True to continue from out_dir/ckpt.pt

Each optimizer step:
  1. set the learning rate from the warmup + cosine schedule
  2. for each micro-batch: forward (under autocast), loss / accum, backward  (gradient accumulation)
  3. clip the gradient norm, AdamW step
Every `eval_interval` steps: estimate train/val loss, print a sample, save a checkpoint (atomic).
"""

import csv
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from minillm.data import SequentialBatches, get_batch, load_split
from minillm.model import GPT, GPTConfig
from minillm.tokenizer import decode, load_tokenizer
from minillm.utils import (
    get_device, get_logger, get_rng_state, load_checkpoint, load_config, save_checkpoint, set_rng_state, set_seed,
)

# Approximate dense bf16/fp16 tensor-core peak FLOP/s, for MFU. Order matters: "A100" must match before "A10".
PEAK_FLOPS = {"H100": 989e12, "A100": 312e12, "L40S": 362e12, "L4": 121e12, "A10": 125e12,
              "4090": 165e12, "3090": 71e12, "V100": 125e12, "T4": 65e12}


def get_lr(step, cfg):
    """Linear warmup, then cosine decay from `lr` down to `min_lr` at `lr_decay_iters`.

    Warmup: at step 0 the weights are random and gradients are large and noisy; Adam's running statistics
    are also empty. Starting with a tiny LR and ramping up avoids an early blow-up.
    Cosine decay: big steps early to make fast progress, then progressively smaller steps so the model can
    settle into a good minimum instead of bouncing around it.
    `wsd_decay_iters` = N > 0 instead holds `lr` flat after warmup and decays only over the last N steps before
    `lr_decay_iters` ("warmup-stable-decay", 1 - sqrt shape): a long run can end at any step by setting
    lr_decay_iters and max_iters there on resume, with no commitment to its length up front.
    """
    warmup, decay_iters, lr, min_lr = cfg["warmup_iters"], cfg["lr_decay_iters"], cfg["lr"], cfg["min_lr"]
    if step < warmup:
        return lr * (step + 1) / warmup
    if step >= decay_iters:
        return min_lr
    if n := cfg.get("wsd_decay_iters"):
        progress = max(0.0, (step - (decay_iters - n)) / n)  # 0 until the decay starts, then -> 1
        return min_lr + (1.0 - math.sqrt(progress)) * (lr - min_lr)
    progress = (step - warmup) / (decay_iters - warmup)  # 0 -> 1
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (lr - min_lr)


def configure_optimizer(model, cfg, device_type):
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
        groups, lr=cfg["lr"], betas=(cfg["beta1"], cfg["beta2"]), fused=(device_type == "cuda")
    )


def pick_dtype(name, device_type):
    """Mixed precision: run matmuls in 16-bit where the hardware supports it (2-8x faster, half the memory).

    bf16 (Ampere+ GPUs, e.g. A100/L4/RTX30xx): same range as fp32, no extra tricks needed.
    fp16 (older GPUs, e.g. Colab/Kaggle T4): smaller range, so tiny gradients can underflow to 0 ->
    needs a GradScaler (multiply the loss up before backward, divide gradients back down after).
    CPU/MPS: plain fp32.
    """
    if name != "auto":
        return getattr(torch, name)
    if device_type != "cuda":
        return torch.float32
    # Check native support (compute capability >= 8); is_bf16_supported() also counts slow emulation.
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


@torch.no_grad()
def estimate_loss(model, splits, batch_size, block_size, eval_iters, device, ctx=nullcontext()):
    """Average loss over `eval_iters` random batches per split — one batch alone is too noisy to compare runs.

    The batches come from a fixed-seed generator: every evaluation (every step, every run, every architecture)
    scores the *same* windows, so differences between numbers come from the models, not from batch luck.
    """
    model.eval()
    out = {}
    for name, data in splits.items():
        gen = torch.Generator().manual_seed(1234)
        total = 0.0
        for _ in range(eval_iters):
            x, y = get_batch(data, batch_size, block_size, device, generator=gen)
            with ctx:
                total += model(x, y)[1].item()
        out[name] = total / eval_iters
    model.train()
    return out


def main(argv=None):
    cfg = load_config(argv, defaults={"init_from": None,  # checkpoint to continue pretraining from
                                      "wsd_decay_iters": 0})  # see get_lr

    # --- Distributed Data Parallel (DDP) -------------------------------------------------------------
    # `torchrun` starts one process per GPU and sets RANK/LOCAL_RANK/WORLD_SIZE. Every process holds a full
    # copy of the model and trains on different data; after backward, gradients are averaged across GPUs
    # (all-reduce) so all copies take the identical optimizer step. N GPUs -> ~N x tokens/sec.
    ddp = "RANK" in os.environ
    if ddp:
        rank, local_rank, world = (int(os.environ[k]) for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
        if torch.cuda.is_available():
            device = f"cuda:{local_rank}"
            torch.cuda.set_device(device)
        else:
            device = "cpu"  # CPU DDP (gloo backend): only useful for testing the DDP code path
        dist.init_process_group("nccl" if device.startswith("cuda") else "gloo")
    else:
        rank, local_rank, world = 0, 0, 1
        device = get_device() if cfg["device"] == "auto" else cfg["device"]
    master = rank == 0  # only rank 0 logs, evaluates and saves
    device_type = "cuda" if device.startswith("cuda") else device
    set_seed(cfg["seed"])  # same initial weights on every GPU

    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger(out_dir / "train.log" if master else None)
    log.disabled = not master
    ckpt_path = out_dir / "ckpt.pt"

    if device_type == "cuda":
        # TF32: let fp32 matmuls use tensor cores with a 10-bit mantissa. ~free speed, negligible accuracy cost.
        torch.set_float32_matmul_precision("high")
    dtype = pick_dtype(cfg["dtype"], device_type)
    ctx = torch.autocast(device_type=device_type, dtype=dtype) if dtype != torch.float32 else nullcontext()
    scaler = torch.amp.GradScaler(device_type, enabled=(dtype == torch.float16))

    splits = {s: load_split(cfg["data_dir"], s) for s in ("train", "val")}
    tok = load_tokenizer(cfg["tokenizer"], cfg["data_dir"])
    raw_model = GPT(GPTConfig.from_dict(cfg)).to(device)  # unwrapped: used for eval, sampling, saving
    opt = configure_optimizer(raw_model, cfg, device_type)
    # Re-seed after building the model: (1) each GPU gets its own batch/dropout stream; (2) the data order no
    # longer depends on how many random numbers the init consumed, so two architectures trained with the same
    # seed see exactly the same batches (a fair, paired comparison for ablations).
    set_seed(cfg["seed"] + rank)

    bs, T = cfg["batch_size"], cfg["block_size"]
    assert cfg["grad_accum_steps"] % world == 0, "grad_accum_steps must be divisible by the number of GPUs"
    accum = cfg["grad_accum_steps"] // world  # per GPU, so tokens/step is the same for any GPU count
    tokens_per_step = bs * T * accum * world
    loader = SequentialBatches(splits["train"], bs, T, rank, world) if cfg["data_order"] == "sequential" else None

    def next_train_batch():
        return loader.next(device) if loader else get_batch(splits["train"], bs, T, device)

    start_step = 0
    if cfg["resume"] and ckpt_path.exists():
        ck = load_checkpoint(ckpt_path)
        raw_model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start_step = ck["step"]
        if loader:
            loader.load_state(ck["loader"])
        if ddp:
            set_seed(cfg["seed"] + rank + start_step)  # only rank 0's RNG was saved; give each rank its own
        else:
            set_rng_state(ck["rng"])  # exact, bit-identical continuation (tested)
        log.info(f"resumed from {ckpt_path} at step {start_step}")
    elif cfg["init_from"]:  # continued pretraining: these weights, a fresh optimizer and lr schedule from step 0
        raw_model.load_state_dict(load_checkpoint(cfg["init_from"])["model"])
        log.info(f"initialized from {cfg['init_from']}")
    elif cfg["resume"]:
        log.info(f"resume=True but no checkpoint at {ckpt_path}; starting fresh")

    model = raw_model
    if cfg["compile"]:
        # torch.compile traces the model and generates fused GPU kernels: fewer trips to memory, ~1.5-2x faster.
        # First steps are slow (compiling). Needs Linux + GPU in practice (Triton); keep false on Windows/CPU.
        model = torch.compile(model)
    if ddp:
        model = DDP(model, device_ids=[local_rank] if device_type == "cuda" else None)

    flops_per_step = raw_model.flops_per_token(T) * tokens_per_step
    peak = None
    if device_type == "cuda":
        name = torch.cuda.get_device_name(device)
        peak = next((v * world for k, v in PEAK_FLOPS.items() if k in name), None)
    log.info(f"model {raw_model.num_params():,} params | {world} x {device} | dtype {dtype} | "
             f"compile {cfg['compile']} | {tokens_per_step:,} tokens/step (micro {bs}x{T}, accum {accum}"
             f"{f' x {world} GPUs' if ddp else ''}) | steps {start_step}->{cfg['max_iters']}")

    # CSV log: one row per train-log interval and per eval. Appends when resuming.
    csv_file = csv_log = wandb = None
    if master:
        csv_path = out_dir / "log.csv"
        fields = ["step", "kind", "train_loss", "val_loss", "lr", "grad_norm", "tokens_per_sec", "mfu"]
        append = start_step > 0 and csv_path.exists()
        csv_file = open(csv_path, "a" if append else "w", newline="", encoding="utf-8")
        csv_log = csv.DictWriter(csv_file, fields, restval="")
        if not append:
            csv_log.writeheader()
        if cfg["wandb"]:
            import wandb

            wandb.init(project=cfg["wandb_project"], config=cfg, resume="allow")

    def record(row):
        csv_log.writerow(row)
        csv_file.flush()
        if wandb:
            wandb.log({k: v for k, v in row.items() if k not in ("step", "kind")}, step=row["step"])

    # Start sampling from <|endoftext|> (= "a new document begins") for BPE models, from a newline for char models.
    sample_start = torch.tensor([[tok.eot_token] if hasattr(tok, "eot_token") else tok.encode("\n")],
                                dtype=torch.long, device=device)

    def evaluate(step):
        losses = estimate_loss(raw_model, splits, bs, T, cfg["eval_iters"], device, ctx)
        log.info(f"step {step:6d} | EVAL train {losses['train']:.4f} | val {losses['val']:.4f}")
        record(dict(step=step, kind="eval", train_loss=losses["train"], val_loss=losses["val"]))
        if cfg["sample_len"]:
            raw_model.eval()
            with ctx:
                ids = raw_model.generate(sample_start, cfg["sample_len"], temperature=0.8, top_k=200)
            raw_model.train()
            log.info("sample:\n" + decode(tok, ids[0].tolist()))
        return losses

    losses = evaluate(0) if master and start_step == 0 else None
    t_last = t_start = time.time()
    for step in range(start_step, cfg["max_iters"]):
        lr = get_lr(step, cfg)
        for group in opt.param_groups:
            group["lr"] = lr

        loss_accum = torch.zeros((), device=device)
        for micro in range(accum):
            x, y = next_train_batch()
            if ddp:
                # All-reduce gradients only on the last micro-step; earlier ones just accumulate locally.
                model.require_backward_grad_sync = micro == accum - 1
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
        grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg["grad_clip"])
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

        done = step + 1
        if done % cfg["log_interval"] == 0:
            if ddp:  # report the loss averaged over all GPUs (SUM / world: ReduceOp.AVG is NCCL-only)
                dist.all_reduce(loss_accum, op=dist.ReduceOp.SUM)
                loss_accum /= world
            loss_val = loss_accum.item()  # .item() waits for the GPU, so the timing below is honest
            elapsed = time.time() - t_last
            tps = tokens_per_step * cfg["log_interval"] / elapsed
            # MFU (model FLOPs utilization): useful FLOPs we did / what the GPU could do at its peak.
            # ~40-50% is very good for this model size; <20% means something is bottlenecked.
            mfu = flops_per_step * cfg["log_interval"] / elapsed / peak if peak else None
            log.info(f"step {done:6d} | loss {loss_val:.4f} | lr {lr:.2e} | norm {grad_norm:.2f} | "
                     f"{elapsed / cfg['log_interval'] * 1000:.0f} ms/step | {tps:,.0f} tok/s"
                     + (f" | MFU {mfu * 100:.1f}%" if mfu else ""))
            if master:
                record(dict(step=done, kind="train", train_loss=loss_val, lr=lr, grad_norm=grad_norm.item(),
                            tokens_per_sec=tps, mfu=mfu if mfu else ""))
            t_last = time.time()

        # Wall-clock budget (Kaggle kills a session at 12 h): save and stop cleanly, then resume in the next session.
        # Rank 0 decides and broadcasts, so all GPUs stop at the same step (a rank left waiting would hang).
        stop = False
        if cfg.get("max_hours"):
            flag = torch.tensor(float(time.time() - t_start > cfg["max_hours"] * 3600), device=device)
            if ddp:
                dist.broadcast(flag, 0)
            stop = bool(flag.item())

        if master and (done % cfg["eval_interval"] == 0 or done == cfg["max_iters"] or stop):
            losses = evaluate(done)
            # Saved AFTER eval + sampling, so the stored RNG state is exactly what the next step would use.
            save_checkpoint(ckpt_path, {
                "model": raw_model.state_dict(), "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
                "step": done, "config": cfg, "rng": get_rng_state(), "val_loss": losses["val"],
                "loader": loader.state() if loader else None,
            })
            log.info(f"saved {ckpt_path}")
            t_last = time.time()  # don't count eval time in tokens/sec
        if stop:
            log.info(f"max_hours={cfg['max_hours']} reached at step {done}: checkpoint saved, stopping. "
                     "Run the same command with --resume=True to continue.")
            break

    if master:
        csv_file.close()
        if wandb:
            wandb.finish()
    if ddp:
        dist.destroy_process_group()
    return losses


if __name__ == "__main__":
    main()
