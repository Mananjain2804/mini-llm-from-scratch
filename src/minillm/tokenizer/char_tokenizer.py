"""Character-level tokenizer: every distinct character in the corpus is one token.

Why start here? A model only sees integers, so text must be turned into a sequence of IDs
("tokenization"). Character-level is the simplest possible scheme: the vocabulary is tiny
(~65 symbols for Shakespeare), there are no unknown words, and you can debug it by eye.
The cost is long sequences — one token per letter — which is why real LLMs use BPE (M1.1),
where common chunks like " the" become a single token.
"""

import json
from pathlib import Path


class CharTokenizer:
    def __init__(self, chars):
        # Token ID = position in the sorted character list. Sorting makes IDs deterministic:
        # the same corpus always produces the same vocabulary.
        self.chars = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}  # "string to int"

    @classmethod
    def from_text(cls, text):
        """Build the vocabulary from every unique character in `text`."""
        return cls(sorted(set(text)))

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, text):
        """str -> list of token IDs. Raises KeyError on a character not in the vocabulary."""
        return [self.stoi[c] for c in text]

    def decode(self, ids):
        """list of token IDs -> str. Accepts any iterable of ints (list, numpy array, tensor.tolist())."""
        return "".join(self.chars[int(i)] for i in ids)

    def save(self, path):
        """Write the vocabulary to `meta.json` so training and sampling decode IDs the same way."""
        meta = {"vocab_size": self.vocab_size, "chars": self.chars}
        Path(path).write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["chars"])
