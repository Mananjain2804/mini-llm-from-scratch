import math
import os

import numpy as np
import pytest
import torch

from minillm import sample, train
from minillm.tokenizer.char_tokenizer import CharTokenizer
from minillm.utils import load_checkpoint

TEXT = "To be, or not to be, that is the question:\nWhether 'tis nobler in the mind to suffer\n" * 200


def make_data(d):
    tok = CharTokenizer.from_text(TEXT)
    ids = np.array(tok.encode(TEXT), dtype=np.uint16)
    n = int(0.9 * len(ids))
    ids[:n].tofile(d / "train.bin")
    ids[n:].tofile(d / "val.bin")
    tok.save(d / "meta.json")
    return tok.vocab_size


def args(tmp_path, out, **kw):
    base = dict(data_dir=str(tmp_path), out_dir=str(tmp_path / out), vocab_size=make_data(tmp_path),
                block_size=32, n_layer=2, n_head=2, n_embd=32, batch_size=8, eval_iters=4, sample_len=20,
                log_interval=3, device="cpu")
    return ["configs/tiny_test.yaml"] + [f"--{k}={v!r}" if isinstance(v, str) else f"--{k}={v}"
                                         for k, v in {**base, **kw}.items()]


def test_training_reduces_loss_and_sampling_works(tmp_path):
    losses = train.main(args(tmp_path, "run", max_iters=150, eval_interval=150, lr_decay_iters=150))
    assert losses["val"] < 2.0, losses  # starts at ~ln(vocab) ~ 3.2; reaches ~1.55 in 150 steps
    ck = tmp_path / "run" / "ckpt.pt"
    out = sample.main([f"--ckpt={str(ck)!r}", "--prompt='To be'", "--max_new_tokens=30", "--device='cpu'"])
    assert out[0].startswith("To be") and len(out[0]) == len("To be") + 30


@pytest.mark.parametrize("data_order", ["random", "sequential"])
def test_resume_matches_uninterrupted_run_exactly(tmp_path, data_order):
    common = dict(lr_decay_iters=12, warmup_iters=2, eval_interval=6, dropout=0.1,  # dropout -> RNG matters
                  data_order=data_order)
    train.main(args(tmp_path, "straight", max_iters=12, **common))
    train.main(args(tmp_path, "resumed", max_iters=6, **common))  # "preempted" at step 6
    train.main(args(tmp_path, "resumed", max_iters=12, resume=True, **common))

    a = load_checkpoint(tmp_path / "straight" / "ckpt.pt")
    b = load_checkpoint(tmp_path / "resumed" / "ckpt.pt")
    assert a["step"] == b["step"] == 12
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), k
    assert math.isclose(a["val_loss"], b["val_loss"])


def test_init_from_starts_from_those_weights(tmp_path):
    base = train.main(args(tmp_path, "base", max_iters=30, eval_interval=30, lr_decay_iters=30))
    ck = str(tmp_path / "base" / "ckpt.pt")
    cont = train.main(args(tmp_path, "cont", max_iters=0, init_from=ck))  # max_iters=0: just the step-0 eval
    assert math.isclose(cont["val"], base["val"]), (cont, base)  # same weights, same fixed eval batches


def test_lr_schedule_shape():
    cfg = dict(warmup_iters=10, lr_decay_iters=100, lr=1.0, min_lr=0.1)
    assert math.isclose(train.get_lr(0, cfg), 0.1)  # warmup starts small
    assert math.isclose(train.get_lr(9, cfg), 1.0)  # reaches peak at end of warmup
    assert math.isclose(train.get_lr(10, cfg), 1.0)  # cosine starts at peak
    assert math.isclose(train.get_lr(55, cfg), 0.55)  # halfway: midpoint of lr and min_lr
    assert math.isclose(train.get_lr(100, cfg), 0.1) and math.isclose(train.get_lr(500, cfg), 0.1)

    wsd = dict(cfg, wsd_decay_iters=40)  # flat until step 60, then 1 - sqrt down to min_lr at 100
    assert math.isclose(train.get_lr(9, wsd), 1.0) and math.isclose(train.get_lr(60, wsd), 1.0)
    assert math.isclose(train.get_lr(70, wsd), 0.55)  # a quarter in: 1 - sqrt(0.25) = half way
    assert math.isclose(train.get_lr(100, wsd), 0.1)


def test_gpt2_124m_config_smoke_on_cpu(tmp_path):
    """The real gpt2_124m.yaml (sequential sharded data, GPT-2 tokenizer, vocab 50304), shrunk via overrides."""
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    ids = np.array(([enc.eot_token] + enc.encode_ordinary(TEXT)) * 3, dtype=np.uint16)
    third = len(ids) // 3
    ids[:third].tofile(tmp_path / "val_000000.bin")
    ids[third : 2 * third].tofile(tmp_path / "train_000000.bin")
    ids[2 * third :].tofile(tmp_path / "train_000001.bin")

    over = dict(data_dir=repr(str(tmp_path)), out_dir=repr(str(tmp_path / "out")), n_layer=2, n_head=2, n_embd=32,
                block_size=32, batch_size=4, grad_accum_steps=2, max_iters=30, lr_decay_iters=30, warmup_iters=3,
                lr=3e-3, eval_interval=30, eval_iters=2, log_interval=10, sample_len=8, compile=False,
                resume=False, device="'cpu'")
    losses = train.main(["configs/gpt2_124m.yaml"] + [f"--{k}={v}" for k, v in over.items()])
    assert losses["val"] < math.log(50304) - 2, losses  # starts at ~10.8 = ln(vocab)
    ck = load_checkpoint(tmp_path / "out" / "ckpt.pt")
    assert ck["loader"]["pos"] > 0  # sequential loader position is checkpointed

    # Wall-clock budget (Kaggle's 12 h sessions): an exhausted budget saves after the next step and stops.
    over.update(max_iters=60, lr_decay_iters=60, resume=True, max_hours=1e-9)
    train.main(["configs/gpt2_124m.yaml"] + [f"--{k}={v}" for k, v in over.items()])
    assert load_checkpoint(tmp_path / "out" / "ckpt.pt")["step"] == 31


def _ddp_worker(rank, world, argv, port):
    # What `torchrun` would set. (torchrun itself can't start on Windows: this PyTorch build lacks libuv.)
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world),
                      MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), USE_LIBUV="0")
    train.main(argv)


def test_ddp_two_processes_match_single_process(tmp_path):
    """2 CPU processes x accum 2 must give the same weights as 1 process x accum 4 (same data, gradients averaged)."""
    common = dict(data_order="sequential", max_iters=6, lr_decay_iters=6, warmup_iters=2, eval_interval=6,
                  grad_accum_steps=4, dropout=0.0, sample_len=0, log_interval=3,
                  max_hours=100)  # never reached, but exercises the per-step stop broadcast across ranks
    train.main(args(tmp_path, "single", **common))
    ddp_argv = args(tmp_path, "ddp", **common)
    port = 29500 + os.getpid() % 1000
    torch.multiprocessing.spawn(_ddp_worker, args=(2, ddp_argv, port), nprocs=2, join=True)

    a = load_checkpoint(tmp_path / "single" / "ckpt.pt")["model"]
    b = load_checkpoint(tmp_path / "ddp" / "ckpt.pt")["model"]
    for k in a:
        assert torch.allclose(a[k], b[k], atol=1e-5), k  # not bit-equal: float sums happen in a different order
