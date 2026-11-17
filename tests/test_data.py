import numpy as np
import torch

from minillm.data import get_batch, load_split


def test_get_batch_targets_are_inputs_shifted_by_one(tmp_path):
    np.arange(1000, dtype=np.uint16).tofile(tmp_path / "train.bin")
    data = load_split(tmp_path, "train")
    x, y = get_batch(data, batch_size=16, block_size=8)

    assert x.shape == y.shape == (16, 8)
    assert x.dtype == y.dtype == torch.int64
    assert torch.equal(y, x + 1)  # data is 0,1,2,... so "next token" is always +1
    assert torch.equal(x[:, 1:], x[:, :-1] + 1)  # each row is a contiguous window
    assert int(y.max()) < 1000  # never reads past the end
