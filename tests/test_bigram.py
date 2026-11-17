import math

import numpy as np

from minillm.bigram import main
from minillm.tokenizer.char_tokenizer import CharTokenizer


def test_bigram_end_to_end_learns_deterministic_text(tmp_path):
    # In "abcd" repeated, the next char is fully determined by the current one -> loss should go ~0.
    text = "abcd" * 2000
    tok = CharTokenizer.from_text(text)
    ids = np.array(tok.encode(text), dtype=np.uint16)
    ids[:7000].tofile(tmp_path / "train.bin")
    ids[7000:].tofile(tmp_path / "val.bin")
    tok.save(tmp_path / "meta.json")

    common = [f"--data_dir={tmp_path}", "--eval_iters=10", "--sample_len=20", "--device=cpu"]
    start = main(common + ["--max_iters=0"])
    assert abs(start["val"] - math.log(4)) < 1e-4  # zero init = uniform guess = ln(vocab)

    end = main(common + ["--max_iters=200", "--eval_interval=200", "--lr=0.1"])
    assert end["val"] < 0.05
