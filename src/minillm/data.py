"""Loading token files and cutting them into training batches.

Language modeling = predict the next token. So a training example is a window of `block_size`
tokens `x`, and its targets `y` are the same window shifted one step right: at every position t
the model sees x[0..t] and must predict y[t] = x[t+1]. One window therefore gives `block_size`
training examples at once.

A split is stored either as one file `<split>.bin` (Shakespeare) or as shards `<split>_000000.bin`,
`<split>_000001.bin`, ... (FineWeb: ~100M tokens each, so no single file gets huge and a preparation
run can be stopped/extended shard by shard). `load_split` returns a list of memmaps either way.

Two ways to draw training batches:
  random      `get_batch`: windows at uniformly random offsets. Simple; fine for small data / many epochs.
  sequential  `SequentialBatches`: walk the shards in order, every token seen once per epoch. Standard for
              large-scale pretraining where we do ~1 epoch. Resumable, and DDP-aware: each GPU reads a
              disjoint slice.
"""

from pathlib import Path

import numpy as np
import torch


def load_split(data_dir, split):
    """Open a split as a list of read-only uint16 memmaps (nothing is read from disk yet)."""
    d = Path(data_dir)
    files = [d / f"{split}.bin"] if (d / f"{split}.bin").exists() else sorted(d.glob(f"{split}_*.bin"))
    if not files:
        raise FileNotFoundError(f"no {split}.bin or {split}_*.bin in {d}")
    return [np.memmap(f, dtype=np.uint16, mode="r") for f in files]


def _to_device(t, device):
    # Pinned (page-locked) CPU memory lets the copy to the GPU run asynchronously with compute.
    if str(device).startswith("cuda"):
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


def get_batch(shards, batch_size, block_size, device="cpu", generator=None):
    """Sample `batch_size` random windows. Returns (x, y), both int64 of shape (B, T).

    Every valid window in every shard is equally likely (windows never straddle two shards).
    Random offsets give each batch a mix of different parts of the corpus, so consecutive gradient
    estimates are less correlated. Uses torch's global RNG (so `set_seed` makes batches reproducible),
    or `generator` if given (eval uses a fixed one to score every model on the same batches).
    """
    if isinstance(shards, np.ndarray):
        shards = [shards]
    n_starts = np.array([len(s) - block_size for s in shards])  # valid window starts per shard
    flat = torch.randint(int(n_starts.sum()), (batch_size,), generator=generator).numpy()
    shard_of = np.searchsorted(np.cumsum(n_starts), flat, side="right")
    offsets = flat - np.concatenate([[0], np.cumsum(n_starts)])[shard_of]
    # uint16 -> int64: PyTorch embedding lookups and cross_entropy targets need int64 ("long") indices.
    x = torch.stack([torch.from_numpy(shards[s][i : i + block_size].astype(np.int64))
                     for s, i in zip(shard_of, offsets)])
    y = torch.stack([torch.from_numpy(shards[s][i + 1 : i + 1 + block_size].astype(np.int64))
                     for s, i in zip(shard_of, offsets)])
    return _to_device(x, device), _to_device(y, device)


class SequentialBatches:
    """Read the shards front to back, B*T tokens per batch; wraps to the first shard after the last.

    DDP: with `world_size` GPUs, each step consumes world_size*B*T tokens; GPU `rank` takes the rank-th
    slice, so no two GPUs ever train on the same tokens. The leftover tail of a shard (< one step) is skipped.
    `state()` / `load_state()` go into the checkpoint so a resumed run continues at the exact token.
    """

    def __init__(self, shards, batch_size, block_size, rank=0, world_size=1):
        self.shards, self.B, self.T, self.rank, self.world = shards, batch_size, block_size, rank, world_size
        assert all(len(s) > world_size * batch_size * block_size + 1 for s in shards), "shard too small"
        self.shard, self.pos = 0, 0

    def state(self):
        return {"shard": self.shard, "pos": self.pos}

    def load_state(self, state):
        self.shard, self.pos = state["shard"], state["pos"]

    def next(self, device="cpu"):
        B, T = self.B, self.T
        if self.pos + self.world * B * T + 1 > len(self.shards[self.shard]):
            self.shard, self.pos = (self.shard + 1) % len(self.shards), 0
        start = self.pos + self.rank * B * T
        buf = torch.from_numpy(self.shards[self.shard][start : start + B * T + 1].astype(np.int64))
        self.pos += self.world * B * T
        x, y = buf[:-1].view(B, T), buf[1:].view(B, T)  # y is x shifted by one token
        return _to_device(x, device), _to_device(y, device)
