"""Generate text from a trained checkpoint.

Run:  python -m minillm.sample --ckpt=checkpoints/tiny_test/ckpt.pt --prompt=ROMEO: --max_new_tokens=300
      python -m minillm.sample --ckpt=... --temperature=0.6 --top_p=0.9 --num_samples=3

`--prompt` is parsed like other overrides: plain words stay text; to include escapes like a newline,
quote it as a Python string:  --prompt='"KING:\n"'
For char models the vocabulary is read from the checkpoint's data_dir/meta.json.
"""

import torch

from minillm.model import GPT, GPTConfig
from minillm.tokenizer import decode, load_tokenizer
from minillm.utils import get_device, load_checkpoint, load_config, set_seed

DEFAULTS = dict(
    ckpt="checkpoints/char_shakespeare/ckpt.pt",
    prompt="\n",
    max_new_tokens=500,
    num_samples=1,
    temperature=0.8,
    top_k=200,
    top_p=None,
    seed=1337,
    device="auto",
)


def main(argv=None):
    cfg = load_config(argv, defaults=DEFAULTS)
    set_seed(cfg["seed"])
    device = get_device() if cfg["device"] == "auto" else cfg["device"]

    ck = load_checkpoint(cfg["ckpt"])
    train_cfg = ck["config"]
    model = GPT(GPTConfig.from_dict(train_cfg))
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    tok = load_tokenizer(train_cfg["tokenizer"], train_cfg["data_dir"])

    start = torch.tensor([tok.encode(str(cfg["prompt"]))], dtype=torch.long, device=device)
    samples = []
    for _ in range(cfg["num_samples"]):
        ids = model.generate(start, cfg["max_new_tokens"], cfg["temperature"], cfg["top_k"], cfg["top_p"])
        samples.append(decode(tok, ids[0].tolist()))
        print(samples[-1], "\n" + "-" * 60)
    return samples


if __name__ == "__main__":
    main()
