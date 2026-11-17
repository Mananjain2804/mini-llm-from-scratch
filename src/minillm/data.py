"""Loading token files and cutting them into training batches.

Language modeling = predict the next token. So a training example is a window of `block_size`
tokens `x`, and its targets `y` are the same window shifted one step right: at every position t
the model sees x[0..t] and must predict y[t] = x[t+1]. One window therefore gives `block_size`
training examples at once.

Sharded / DDP-aware loading for the big datasets is added in M1.2.
"""

from pathlib import Path

import numpy as np
import torch


def load_split(data_dir, split):
    """Open `<data_dir>/<split>.bin` (raw uint16 token IDs) as a read-only memmap — nothing is read yet."""
    return np.memmap(Path(data_dir) / f"{split}.bin", dtype=np.uint16, mode="r")


def get_batch(data, batch_size, block_size, device="cpu"):
    """Sample `batch_size` random windows from `data`. Returns (x, y), both int64 of shape (B, T).

    Random offsets (rather than walking the file in order) give each batch a mix of different parts
    of the corpus, which makes gradient estimates less correlated from step to step.
    Uses torch's RNG, so `set_seed` makes batch selection reproducible.
    """
    starts = torch.randint(len(data) - block_size, (batch_size,)).tolist()
    # uint16 -> int64: PyTorch embedding lookups and cross_entropy targets need int64 ("long") indices.
    x = torch.stack([torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in starts])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in starts])
    return x.to(device), y.to(device)
