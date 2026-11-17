import numpy as np
import torch

from minillm.data import SequentialBatches, get_batch, load_split


def test_get_batch_targets_are_inputs_shifted_by_one(tmp_path):
    np.arange(1000, dtype=np.uint16).tofile(tmp_path / "train.bin")
    data = load_split(tmp_path, "train")
    x, y = get_batch(data, batch_size=16, block_size=8)

    assert x.shape == y.shape == (16, 8)
    assert x.dtype == y.dtype == torch.int64
    assert torch.equal(y, x + 1)  # data is 0,1,2,... so "next token" is always +1
    assert torch.equal(x[:, 1:], x[:, :-1] + 1)  # each row is a contiguous window
    assert int(y.max()) < 1000  # never reads past the end


def test_sharded_random_batches_never_straddle_shards(tmp_path):
    # Shard k holds values k*1000 .. k*1000+99, so a window crossing shards would break the +1 pattern.
    for k in range(3):
        np.arange(k * 1000, k * 1000 + 100, dtype=np.uint16).tofile(tmp_path / f"train_{k:06d}.bin")
    shards = load_split(tmp_path, "train")
    assert len(shards) == 3
    torch.manual_seed(0)
    x, y = get_batch(shards, batch_size=500, block_size=10)
    assert torch.equal(y, x + 1) and torch.equal(x[:, 1:], x[:, :-1] + 1)
    assert set((x[:, 0] // 1000).tolist()) == {0, 1, 2}  # all shards get sampled


def test_sequential_batches_cover_tokens_once_and_split_across_ranks(tmp_path):
    for k in range(2):
        np.arange(k * 1000, k * 1000 + 200, dtype=np.uint16).tofile(tmp_path / f"train_{k:06d}.bin")
    shards = load_split(tmp_path, "train")

    # Two DDP ranks, B=2, T=5: each step consumes 2*2*5 = 20 tokens.
    r0, r1 = (SequentialBatches(shards, 2, 5, rank=r, world_size=2) for r in (0, 1))
    seen = []
    for _ in range(18):  # 9 steps per shard (180 of 200 tokens, tail skipped), then wraps to shard 1
        for loader in (r0, r1):
            x, y = loader.next()
            assert torch.equal(y, x + 1)
            seen += x.flatten().tolist()
    assert len(seen) == len(set(seen))  # no token read twice across ranks/steps
    assert min(seen) == 0 and max(seen) >= 1000  # moved on to the second shard

    # Resume: a fresh loader with restored state continues exactly where r0 left off.
    r0b = SequentialBatches(shards, 2, 5, rank=0, world_size=2)
    r0b.load_state(r0.state())
    assert torch.equal(r0b.next()[0], r0.next()[0])
