import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import tiktoken

spec = importlib.util.spec_from_file_location("prep", Path(__file__).parents[1] / "scripts" / "prepare_fineweb.py")
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)

VAL = [f"valdoc {i} about the water cycle." for i in range(20)]
SOURCES = {  # (dataset, config name or data_files glob) -> documents
    ("HuggingFaceFW/fineweb-edu", "sample-10BT"): VAL + [f"sample doc {i}." for i in range(500)],
    ("edu", "data/dump/*.parquet"): [f"edu page {i} on chemistry." for i in range(3000)] + VAL[:5],  # dump has val docs
    ("books", None): [f"bookstart {i} " + "once upon a time " * 60 for i in range(100)],
}


class FakeStream:
    def __init__(self, texts):
        self.texts = texts

    def iter(self, batch_size):
        for i in range(0, len(self.texts), batch_size):
            yield {"text": self.texts[i : i + batch_size]}


def fake_load_dataset(path, split, streaming, name=None, data_files=None):
    return FakeStream(SOURCES[(path, data_files or name)])


def run(monkeypatch, out, *argv):
    monkeypatch.setattr(prep, "load_dataset", fake_load_dataset)
    monkeypatch.setattr(sys, "argv", ["prep", "--out_dir", str(out), "--threads", "1", *argv])
    prep.main()
    return json.loads((out / "meta.json").read_text())


def test_mix_shares_skip_and_val_kept_out(tmp_path, monkeypatch):
    enc = tiktoken.get_encoding("gpt2")
    m = run(monkeypatch, tmp_path / "mix", "--val_tokens", "60", "--num_tokens", "12000", "--shard_size", "4000",
            "--mix", "edu:data/dump/*.parquet:0.8", "books::0.2:1000")
    assert [s["file"] for s in m["shards"]] == ["val_000000.bin"] + [f"train_00000{i}.bin" for i in range(3)]
    edu, books = m["mix_tokens"]
    assert abs(books / (edu + books) - 0.2) < 0.02  # token shares follow the weights

    shards = [enc.decode(np.fromfile(tmp_path / "mix" / f"train_00000{i}.bin", dtype=np.uint16).tolist())
              for i in range(3)]
    for s in shards:  # every shard holds the mix, not one source after the other
        assert 0.1 < s.count("once upon") * 4 / 4000 < 0.3  # "once upon a time " = 4 tokens; 4,000 per shard
    train = "".join(shards)
    val = enc.decode(np.fromfile(tmp_path / "mix" / "val_000000.bin", dtype=np.uint16).tolist())
    assert "valdoc 0 " in val and "valdoc" not in train  # val docs in the dump are kept out
    assert "bookstart 4 " not in train and "bookstart 5 " in train  # skipping 1,000 tokens drops 5 books (244 each)


def test_single_dataset_unchanged(tmp_path, monkeypatch):
    """No --mix: val, then skipped and kept train shards from one stream, as before."""
    full = run(monkeypatch, tmp_path / "full", "--val_tokens", "60", "--num_tokens", "1000", "--shard_size", "500")
    part = run(monkeypatch, tmp_path / "part", "--val_tokens", "60", "--skip_tokens", "500", "--num_tokens", "500",
               "--shard_size", "500")
    assert part["skip_tokens"] == 500 and full["mix"] is None
    for a, b in [("val_000000", "val_000000"), ("train_000001", "train_000000")]:  # skip reproduces the next shard
        assert (tmp_path / "full" / f"{a}.bin").read_bytes() == (tmp_path / "part" / f"{b}.bin").read_bytes()
