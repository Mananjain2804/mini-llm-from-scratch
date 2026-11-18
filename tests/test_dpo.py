import json
import math

import torch
import torch.nn.functional as F

from minillm import dpo
from minillm.chat import add_chat_tokens
from minillm.model import GPT, GPTConfig
from minillm.utils import load_checkpoint, save_checkpoint


def test_dpo_loss_math():
    # policy == reference: rewards 0, loss = -log sigmoid(0) = ln 2
    z = torch.zeros(3)
    loss, r_w, r_l = dpo.dpo_loss(z, z, z, z, beta=0.1)
    assert math.isclose(loss.item(), math.log(2), rel_tol=1e-6) and (r_w == 0).all() and (r_l == 0).all()
    # by hand: beta 0.5, policy raised chosen by 2 nats and lowered rejected by 1 -> r_w = 1, r_l = -0.5
    pi_w = torch.tensor([2.0], requires_grad=True)
    pi_l = torch.tensor([-1.0], requires_grad=True)
    loss, r_w, r_l = dpo.dpo_loss(pi_w, pi_l, torch.zeros(1), torch.zeros(1), beta=0.5)
    assert math.isclose(r_w.item(), 1.0) and math.isclose(r_l.item(), -0.5)
    assert math.isclose(loss.item(), math.log(1 + math.exp(-1.5)), rel_tol=1e-6)
    loss.backward()  # gradient descent raises the chosen answer's log-prob and lowers the rejected one's
    assert pi_w.grad.item() < 0 < pi_l.grad.item()


def test_answer_logprobs_counts_only_answer_tokens():
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=64, block_size=16, n_layer=1, n_head=2, n_embd=16)).eval()
    x = torch.randint(0, 64, (1, 6))
    y = torch.tensor([[-100, -100, -100, 5, 7, -100]])  # only positions 3 and 4 are "answer"
    with torch.no_grad():
        logp = F.log_softmax(model(x)[0], -1)[0]
        expected = logp[3, 5] + logp[4, 7]
        assert torch.allclose(dpo.answer_logprobs(model, x, y), expected.view(1), atol=1e-5)


def test_dpo_raises_the_reward_margin(tmp_path):
    """Tiny SFT model, one preference pair: training must make the chosen answer win (margin > 0)."""
    cfg = dict(vocab_size=50304, block_size=64, n_layer=1, n_head=2, n_embd=16, tokenizer="gpt2", stage="sft")
    torch.manual_seed(0)
    model = add_chat_tokens(GPT(GPTConfig.from_dict(cfg)))
    save_checkpoint(tmp_path / "sft.pt", {"model": model.state_dict(), "config": cfg})
    pair = {"prompt": "Is the sky blue?", "chosen": "Yes, on a clear day.", "rejected": "No idea, go away."}
    for name, n in (("train", 8), ("val", 2)):
        (tmp_path / f"{name}.jsonl").write_text((json.dumps(pair) + "\n") * n)
    out = tmp_path / "dpo"
    m = dpo.main(["configs/dpo.yaml", f"--init_from={str(tmp_path / 'sft.pt')!r}", f"--data_dir={str(tmp_path)!r}",
                  f"--out_dir={str(out)!r}", "--device='cpu'", "--batch_size=2", "--grad_accum_steps=1",
                  "--max_iters=20", "--lr=1.0e-3", "--min_lr=1.0e-4", "--warmup_iters=2", "--lr_decay_iters=20",
                  "--eval_interval=20", "--eval_pairs=0", "--sample_len=4", "--log_interval=10"])
    # from margin 0 and loss ln 2 at step 0 (policy == reference)
    assert m["margin"] > 0.2 and m["acc"] == 1.0 and m["loss"] < math.log(2)
    assert load_checkpoint(out / "ckpt.pt")["config"]["stage"] == "dpo"


def test_dpo_resume_matches_an_uninterrupted_run(tmp_path):
    """20 steps straight == 10 steps, stop, --resume=True for 10 more: bit-identical weights."""
    cfg = dict(vocab_size=50304, block_size=64, n_layer=1, n_head=2, n_embd=16, tokenizer="gpt2", stage="sft")
    torch.manual_seed(0)
    save_checkpoint(tmp_path / "sft.pt", {"model": add_chat_tokens(GPT(GPTConfig.from_dict(cfg))).state_dict(),
                                          "config": cfg})
    pairs = [{"prompt": f"Q{i}?", "chosen": f"good answer {i}", "rejected": f"bad {i} answer"} for i in range(5)]
    for name in ("train", "val"):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs))
    common = [f"--init_from={str(tmp_path / 'sft.pt')!r}", f"--data_dir={str(tmp_path)!r}", "--device='cpu'",
              "--batch_size=2", "--grad_accum_steps=1", "--lr=1.0e-3", "--warmup_iters=2", "--lr_decay_iters=20",
              "--eval_pairs=2", "--sample_len=2", "--log_interval=5"]  # 5 pairs, 2 per step: reshuffles mid-run
    dpo.main(["configs/dpo.yaml", *common, f"--out_dir={str(tmp_path / 'a')!r}", "--max_iters=20", "--eval_interval=20"])
    for n in (10, 20):
        dpo.main(["configs/dpo.yaml", *common, f"--out_dir={str(tmp_path / 'b')!r}", f"--max_iters={n}",
                  "--eval_interval=10", "--resume=True"])
    a, b = (load_checkpoint(tmp_path / d / "ckpt.pt") for d in ("a", "b"))
    assert a["step"] == b["step"] == 20
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
