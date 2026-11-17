"""M1.1 — Byte-level Byte-Pair Encoding (BPE), from scratch. Educational: slow but readable.

Run:  python -m minillm.tokenizer.bpe      (trains on Shakespeare, prints merges, checks GPT-2 parity)

The idea:
  1. Start from raw UTF-8 *bytes*: the vocabulary is the 256 possible byte values. Any text in any
     language, emoji included, can be represented, so there are no "unknown" tokens.
  2. Count every adjacent pair of tokens in the training text. Merge the most frequent pair into a new
     token (e.g. b"t" + b"h" -> b"th"). Repeat until the vocabulary reaches `vocab_size`.
  3. Frequent words become single tokens (" the"); rare words are spelled with a few sub-word pieces.
     Shorter sequences = more text fits in the model's context and training is cheaper per character.

Pre-tokenization: before BPE, text is split with a regex (GPT-2's pattern) into chunks like
"Hello", " world", "!", "'s". Merges never cross chunk boundaries, so we don't get junk tokens like
"dog." or "the cat" that glue punctuation/words together.

Encoding uses a `ranks` table: bytes -> token ID, where a lower ID = merged earlier in training. In each
chunk we repeatedly merge the adjacent pair whose concatenation has the lowest rank. This is exactly the
algorithm tiktoken uses, so loading GPT-2's own ranks (`from_tiktoken`) must reproduce GPT-2's token IDs
exactly. That's our correctness check.

For real training we use tiktoken (Rust, ~100x faster) with GPT-2's vocabulary; this file is for learning.
"""

import json
from collections import Counter
from pathlib import Path

import regex  # like `re` but supports \p{L} (any letter, any language) and possessive quantifiers

# GPT-2's pre-tokenization pattern (as shipped in tiktoken): contractions | optional space + letters |
# optional space + numbers | optional space + punctuation | whitespace runs.
GPT2_SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s"""


def merge_pair(ids, pair, new_id):
    """Replace every occurrence of `pair` (a, b) in `ids` with `new_id`, scanning left to right."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, tokens, pattern=GPT2_SPLIT_PATTERN):
        """tokens: list of bytes, token ID = list index. The first 256 must be the single bytes."""
        self.tokens = list(tokens)
        self.pattern = pattern
        self._split = regex.compile(pattern)
        self.ranks = {}
        for i, b in enumerate(self.tokens):
            self.ranks.setdefault(b, i)  # if two merges ever produce the same bytes, the earlier one wins

    @property
    def vocab_size(self):
        return len(self.tokens)

    @classmethod
    def train(cls, text, vocab_size, pattern=GPT2_SPLIT_PATTERN, verbose=False):
        """Learn `vocab_size - 256` merges from `text`."""
        assert vocab_size >= 256
        # Identical chunks merge identically, so count each distinct chunk once with its frequency.
        # (" the" appears thousands of times; processing it once is a huge speed-up.)
        words = [[list(chunk.encode("utf-8")), n] for chunk, n in Counter(regex.findall(pattern, text)).items()]
        tokens = [bytes([i]) for i in range(256)]

        for new_id in range(256, vocab_size):
            pairs = Counter()
            for ids, n in words:
                for pair in zip(ids, ids[1:]):
                    pairs[pair] += n
            if not pairs:
                break  # every chunk is already a single token
            best = max(pairs, key=pairs.get)  # most frequent adjacent pair (ties: first seen)
            tokens.append(tokens[best[0]] + tokens[best[1]])
            words = [[merge_pair(ids, best, new_id), n] if len(ids) > 1 else [ids, n] for ids, n in words]
            if verbose:
                print(f"merge {new_id - 255:4d}: {tokens[best[0]]!r} + {tokens[best[1]]!r} -> {tokens[-1]!r}"
                      f"  ({pairs[best]:,} times)")
        return cls(tokens, pattern)

    def _encode_chunk(self, data):
        parts = [bytes([b]) for b in data]
        while len(parts) > 1:
            # Find the adjacent pair whose merged bytes were learned earliest (lowest rank)...
            best_i, best_rank = None, None
            for i in range(len(parts) - 1):
                rank = self.ranks.get(parts[i] + parts[i + 1])
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_i, best_rank = i, rank
            if best_i is None:
                break  # no learned merge applies anymore
            # ...and merge it.
            parts[best_i : best_i + 2] = [parts[best_i] + parts[best_i + 1]]
        return [self.ranks[p] for p in parts]

    def encode(self, text):
        ids = []
        for chunk in self._split.findall(text):
            ids.extend(self._encode_chunk(chunk.encode("utf-8")))
        return ids

    def decode(self, ids):
        # A token can hold part of a multi-byte character, so join bytes first, then decode once.
        # errors="replace": an arbitrary ID sequence may not be valid UTF-8 (shows as �) instead of crashing.
        return b"".join(self.tokens[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path):
        data = {"pattern": self.pattern, "tokens": [t.hex() for t in self.tokens]}
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([bytes.fromhex(t) for t in data["tokens"]], data["pattern"])

    @classmethod
    def from_tiktoken(cls, name="gpt2"):
        """Load OpenAI's real merge table into OUR encoder (to check our algorithm reproduces theirs)."""
        import tiktoken

        enc = tiktoken.get_encoding(name)
        ranked = sorted(enc._mergeable_ranks.items(), key=lambda kv: kv[1])
        assert [r for _, r in ranked] == list(range(len(ranked))), "expected contiguous ranks"
        return cls([b for b, _ in ranked], enc._pat_str)


if __name__ == "__main__":
    import time

    import tiktoken

    src = Path("data/shakespeare_char/input.txt")
    text = src.read_text(encoding="utf-8")
    n = int(0.9 * len(text))
    t0 = time.time()
    tok = BPETokenizer.train(text[:n], vocab_size=512, verbose=False)
    print(f"trained 256 merges on {n:,} chars of Shakespeare in {time.time() - t0:.1f}s")
    print("first 25 merges:", [t.decode("utf-8", "replace") for t in tok.tokens[256:281]])
    print("last 10 merges: ", [t.decode("utf-8", "replace") for t in tok.tokens[-10:]])
    tok.save("data/bpe_shakespeare_512.json")

    val = text[n:]
    gpt2 = tiktoken.get_encoding("gpt2")
    ours = tok.encode(val)
    assert tok.decode(ours) == val
    print(f"val round-trip OK | chars/token: char-level 1.00 | our BPE-512 {len(val) / len(ours):.2f} "
          f"| GPT-2 BPE-50257 {len(val) / len(gpt2.encode(val)):.2f}")

    sample = val[:2000] + " Hello world! It's 2026 — नमस्ते 🙂 x=3.14\n\n  end"
    mine = BPETokenizer.from_tiktoken("gpt2")
    assert mine.encode(sample) == gpt2.encode(sample)
    print(f"GPT-2 parity OK: our encoder with GPT-2's merges == tiktoken on {len(sample):,} chars "
          f"({len(gpt2.encode(sample))} tokens)")
