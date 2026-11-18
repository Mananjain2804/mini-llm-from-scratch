"""M2.3 — Direct Preference Optimization (DPO): teach an SFT model to prefer better answers.

Run:  python scripts/prepare_dpo_data.py                                   (UltraFeedback -> data/dpo/)
      python -m minillm.dpo configs/dpo.yaml --init_from=checkpoints/sft/ckpt.pt
      ... add --resume=True to continue a stopped run from out_dir/ckpt.pt (saved every eval_interval steps)

The data: for a prompt x, two answers, y_w (chosen, rated better) and y_l (rejected).
The classic recipe (RLHF) trains a reward model on such pairs, then optimizes the policy against it with RL (PPO).
DPO (Rafailov et al., 2023) shows that the optimal policy of that RL problem can be written in closed form, so
the reward model can be eliminated and the policy trained directly with a simple classification loss:

    implicit reward     r(x, y) = beta * [ log pi(y|x) - log pi_ref(y|x) ]
    loss                L = -log sigmoid( r(x, y_w) - r(x, y_l) )

pi     = the model being trained (the policy), initialized from the SFT model
pi_ref = a frozen copy of the SFT model (the reference)
log pi(y|x) = sum of the log-probabilities of the answer's tokens, given the prompt.

Read the loss as logistic regression on "which answer is better", where the score is how much MORE likely the
policy makes an answer compared to the reference. Raising y_w and lowering y_l relative to pi_ref both reduce it.
beta sets how far the policy may drift from pi_ref: the reference term acts as a KL penalty (small beta =
weak penalty = bigger changes). The *reward margin* r_w - r_l should rise during training (M2.3 acceptance),
and *reward accuracy* (fraction of pairs with r_w > r_l) should rise above 50%.
"""

import dataclasses
import json
import random
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F

from minillm.chat import encode_chat, get_chat_tokenizer, load_chat_model, to_training_pair
from minillm.sft import collate, log_samples
from minillm.train import configure_optimizer, get_lr, pick_dtype
from minillm.utils import get_device, get_logger, load_checkpoint, load_config, save_checkpoint, set_seed


def dpo_loss(pi_w, pi_l, ref_w, ref_l, beta):
    """Inputs: summed answer log-probs, shape (B,), for chosen (w) and rejected (l) under policy and reference.
    Returns (mean loss, reward of chosen, reward of rejected); the rewards are detached, for logging."""
    r_w = beta * (pi_w - ref_w)  # how much more the policy likes the chosen answer than the reference does
    r_l = beta * (pi_l - ref_l)
    # -log sigmoid(m) = log(1 + e^-m): ~0 when the margin m is large and positive, grows linearly when negative.
    # F.logsigmoid is the numerically stable form.
    loss = -F.logsigmoid(r_w - r_l).mean()
    return loss, r_w.detach(), r_l.detach()


def answer_logprobs(model, x, y):
    """Sum over each row of log p(target token), counting only scored positions (y != -100: the answer)."""
    logits = model(x)[0].float()
    return -F.cross_entropy(logits.transpose(1, 2), y, reduction="none").sum(1)  # ignored positions add 0


def load_pairs(path, enc):
    """jsonl preference pairs -> list of ((x_w, y_w), (x_l, y_l)) training pairs."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out.append(tuple(to_training_pair(*encode_chat(enc, [{"role": "user", "content": r["prompt"]},
                                                                 {"role": "assistant", "content": r[k]}]))
                             for k in ("chosen", "rejected")))
    return out


def batch_logprobs(model, batch, device, ctx):
    """One forward over chosen + rejected stacked into a single (2B, L) batch -> (logp_w, logp_l)."""
    x, y = collate([w for w, _ in batch] + [l for _, l in batch], device)
    with ctx:
        logp = answer_logprobs(model, x, y)
    return logp[: len(batch)], logp[len(batch) :]


def main(argv=None):
    cfg = load_config(argv)
    device = get_device() if cfg["device"] == "auto" else cfg["device"]
    device_type = "cuda" if device.startswith("cuda") else device
    set_seed(cfg["seed"])
    out_dir = Path(cfg["out_dir"])
    log = get_logger(out_dir / "dpo.log")
    if device_type == "cuda":
        torch.set_float32_matmul_precision("high")
    dtype = pick_dtype(cfg["dtype"], device_type)
    ctx = torch.autocast(device_type=device_type, dtype=dtype) if dtype != torch.float32 else nullcontext()
    scaler = torch.amp.GradScaler(device_type, enabled=(dtype == torch.float16))

    enc = get_chat_tokenizer()
    train = load_pairs(Path(cfg["data_dir"]) / "train.jsonl", enc)
    val = load_pairs(Path(cfg["data_dir"]) / "val.jsonl", enc)[: cfg["eval_pairs"] or None]
    ckpt_path = out_dir / "ckpt.pt"
    resume = cfg["resume"] and ckpt_path.exists()
    # Resuming: the policy continues from our last checkpoint; the reference is always the SFT model.
    policy, stage = load_chat_model(str(ckpt_path) if resume else cfg["init_from"], device)
    assert stage == ("dpo" if resume else "sft"), f"expected an {'dpo' if resume else 'sft'} model, got {stage}"
    ref, _ = load_chat_model(cfg["init_from"], device)
    ref.eval().requires_grad_(False)  # frozen: only provides log pi_ref
    fits = lambda pair: max(len(x) for x, _ in pair) <= policy.cfg.block_size  # noqa: E731
    n_train = len(train)
    train, val = [p for p in train if fits(p)], [p for p in val if fits(p)]
    if len(train) < n_train:
        log.info(f"skipped {n_train - len(train):,} training pairs longer than the model's context "
                 f"({policy.cfg.block_size} tokens)")
    policy.train()
    opt = configure_optimizer(policy, cfg, device_type)
    bs, accum, beta = cfg["batch_size"], cfg["grad_accum_steps"], cfg["beta"]

    order = list(range(len(train)))
    random.Random(cfg["seed"]).shuffle(order)
    start, pos = 0, 0
    if resume:
        ck = load_checkpoint(ckpt_path)
        start = ck["step"]
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        else:  # checkpoint written before resume support: Adam's moment estimates restart from zero
            log.info("checkpoint has no optimizer state: AdamW restarts its moment estimates")
        # Data position. Old checkpoints don't store it; their run had not wrapped an epoch, so it's step * pairs/step.
        order, pos = ck.get("order", order), ck.get("pos", start * bs * accum)
        log.info(f"resumed from {ckpt_path} at step {start}")
    elif cfg["resume"]:
        log.info(f"resume=True but no checkpoint at {ckpt_path}; starting fresh")
    log.info(f"policy/ref from {cfg['init_from']} | train {len(train):,} pairs | val {len(val)} | beta {beta} | "
             f"{bs * accum} pairs/step, steps {start}->{cfg['max_iters']} "
             f"({cfg['max_iters'] * bs * accum / len(train):.2f} epochs) | {device} {dtype}")

    @torch.no_grad()
    def evaluate(step):
        policy.eval()
        loss = acc = margin = 0.0
        for i in range(0, len(val), bs):
            batch = val[i : i + bs]
            l, r_w, r_l = dpo_loss(*batch_logprobs(policy, batch, device, ctx), *batch_logprobs(ref, batch, device, ctx),
                                   beta)
            loss += l.item() * len(batch)
            acc += (r_w > r_l).sum().item()
            margin += (r_w - r_l).sum().item()
        policy.train()
        n = len(val)
        log.info(f"step {step:5d} | EVAL val loss {loss / n:.4f} | reward acc {acc / n:.1%} | margin {margin / n:+.4f}")
        log.info(f"step {step:5d} | ended turn with <|end|>: {log_samples(policy, enc, cfg, log):.0%}")
        return dict(loss=loss / n, acc=acc / n, margin=margin / n)

    # step 0: policy == reference == SFT model, so loss = ln 2, margin = 0
    metrics = evaluate(0) if start == 0 else ck.get("val")
    run = dict(loss=0.0, acc=0.0, margin=0.0, r_w=0.0, r_l=0.0)
    for step in range(start, cfg["max_iters"]):
        lr = get_lr(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        for _ in range(accum):
            if pos + bs > len(order):
                random.Random(cfg["seed"] + step).shuffle(order)
                pos = 0
            batch = [train[i] for i in order[pos : pos + bs]]
            pos += bs
            with torch.no_grad():
                ref_w, ref_l = batch_logprobs(ref, batch, device, ctx)
            loss, r_w, r_l = dpo_loss(*batch_logprobs(policy, batch, device, ctx), ref_w, ref_l, beta)
            scaler.scale(loss / accum).backward()
            for k, v in (("loss", loss.item()), ("acc", (r_w > r_l).float().mean().item()),
                         ("margin", (r_w - r_l).mean().item()), ("r_w", r_w.mean().item()), ("r_l", r_l.mean().item())):
                run[k] += v / accum
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg["grad_clip"])
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

        done = step + 1
        if done % cfg["log_interval"] == 0:
            k = cfg["log_interval"]
            log.info(f"step {done:5d} | loss {run['loss'] / k:.4f} | reward acc {run['acc'] / k:.1%} | margin "
                     f"{run['margin'] / k:+.4f} (chosen {run['r_w'] / k:+.4f}, rejected {run['r_l'] / k:+.4f}) | "
                     f"lr {lr:.2e} | norm {norm:.2f}")
            run = dict.fromkeys(run, 0.0)
        if done % cfg["eval_interval"] == 0 or done == cfg["max_iters"]:
            metrics = evaluate(done)
            config = {**cfg, **dataclasses.asdict(policy.cfg), "stage": "dpo", "tokenizer": "gpt2"}
            save_checkpoint(ckpt_path, {"model": policy.state_dict(), "optimizer": opt.state_dict(), "config": config,
                                        "step": done, "val": metrics, "order": order, "pos": pos})
            log.info(f"saved {ckpt_path}")
    return metrics


if __name__ == "__main__":
    main()
