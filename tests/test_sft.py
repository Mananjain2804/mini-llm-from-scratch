import json

import torch

from minillm import sft
from minillm.chat import END, load_chat_model
from minillm.model import GPT, GPTConfig
from minillm.utils import load_checkpoint, save_checkpoint


def test_sft_learns_the_reply_and_saves_a_chat_checkpoint(tmp_path):
    """Tiny random base model, one conversation: SFT must drive the masked loss down and save stage='sft'."""
    cfg = dict(vocab_size=50304, block_size=64, n_layer=1, n_head=2, n_embd=16, tokenizer="gpt2")
    torch.manual_seed(0)
    save_checkpoint(tmp_path / "base.pt", {"model": GPT(GPTConfig.from_dict(cfg)).state_dict(), "config": cfg})
    convo = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello world"}]}
    for name, n in (("train", 8), ("val", 1)):
        (tmp_path / f"{name}.jsonl").write_text((json.dumps(convo) + "\n") * n)
    out = tmp_path / "sft"
    val_loss = sft.main(["configs/sft.yaml", f"--init_from={str(tmp_path / 'base.pt')!r}",
                         f"--data_dir={str(tmp_path)!r}", f"--out_dir={str(out)!r}", "--device='cpu'",
                         "--max_len=64", "--batch_size=4", "--grad_accum_steps=1", "--max_iters=100",
                         "--lr=1.0e-2", "--min_lr=1.0e-3", "--warmup_iters=2", "--lr_decay_iters=100",
                         "--eval_interval=100", "--sample_len=4", "--log_interval=10"])
    assert val_loss < 1.0  # from ~ln(50304) = 10.8: it memorized "hello world<|end|>"

    ck = load_checkpoint(out / "ckpt.pt")
    assert ck["config"]["stage"] == "sft" and ck["step"] == 100
    model, stage = load_chat_model(str(out / "ckpt.pt"))
    assert stage == "sft"  # loaded as-is: the trained chat-token rows are not reset to the mean
    assert torch.equal(model.transformer.wte.weight[END], ck["model"]["transformer.wte.weight"][END])
