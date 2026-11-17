from pathlib import Path


def load_tokenizer(name, data_dir=None):
    """Return an object with .encode(str) -> list[int] and .decode(list[int]) -> str.

    "char": our character tokenizer, vocabulary read from <data_dir>/meta.json.
    "gpt2": OpenAI's GPT-2 BPE via tiktoken (vocab 50257), used for all Phase 1+ training.
    """
    if name == "char":
        from minillm.tokenizer.char_tokenizer import CharTokenizer

        return CharTokenizer.load(Path(data_dir) / "meta.json")
    if name == "gpt2":
        import tiktoken

        return tiktoken.get_encoding("gpt2")
    raise ValueError(f"unknown tokenizer: {name}")


def decode(tok, ids):
    """Decode, skipping IDs the tokenizer doesn't know: the model's padding rows (GPT-2: 50257..50303),
    which an untrained model can still sample."""
    n = getattr(tok, "n_vocab", None) or tok.vocab_size
    return tok.decode([i for i in ids if i < n])
