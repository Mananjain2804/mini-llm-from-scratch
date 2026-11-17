"""Download TinyShakespeare, tokenize it per character, and write train/val token files.

Run:  python scripts/prepare_shakespeare.py

Output (data/shakespeare_char/, gitignored):
  input.txt   raw text (~1.1 MB, ~1.1M characters)
  train.bin   first 90% of the token IDs, as raw uint16
  val.bin     last 10% — held out, never trained on, used to measure generalization
  meta.json   the vocabulary, so IDs can be decoded back to text

Why uint16 + .bin? Each token ID fits in 2 bytes (vocab < 65,536), and a raw binary file can be
opened later with `np.memmap`, which reads slices straight from disk without loading the whole
file into RAM. Overkill for 1 MB, essential for the multi-GB datasets in Phase 1 — same code path.
"""

import urllib.request
from pathlib import Path

import numpy as np

from minillm.tokenizer.char_tokenizer import CharTokenizer

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
OUT = Path(__file__).resolve().parents[1] / "data" / "shakespeare_char"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = OUT / "input.txt"
    if not raw.exists():
        print(f"Downloading {URL}")
        urllib.request.urlretrieve(URL, raw)
    text = raw.read_text(encoding="utf-8")

    # Vocabulary from the whole text (train + val). Only the *set of characters* is shared;
    # val content is still never trained on. Avoids val crashing on a char unseen in train.
    tok = CharTokenizer.from_text(text)
    ids = tok.encode(text)
    assert tok.decode(ids) == text, "round-trip failed"  # M0.2 acceptance check, on the full corpus
    assert tok.vocab_size < 2**16, "vocab too large for uint16"

    # Split by position, not randomly: val is a contiguous unseen chunk at the end of the text.
    # (A random character-level split would put val chars in the middle of train sentences = leakage.)
    ids = np.array(ids, dtype=np.uint16)
    n = int(0.9 * len(ids))
    ids[:n].tofile(OUT / "train.bin")
    ids[n:].tofile(OUT / "val.bin")
    tok.save(OUT / "meta.json")

    print(f"characters: {len(text):,}  vocab_size: {tok.vocab_size}")
    print(f"vocab: {''.join(tok.chars)!r}")
    print(f"train tokens: {n:,}  val tokens: {len(ids) - n:,}  -> {OUT}")


if __name__ == "__main__":
    main()
