import pytest
import tiktoken

from minillm.tokenizer.bpe import BPETokenizer
from minillm.tokenizer.char_tokenizer import CharTokenizer

TEXT = "First Citizen:\nBefore we proceed any further, hear me speak.\n\nAll:\nSpeak, speak!  'Tis O'er?"


def test_char_roundtrip_and_save_load(tmp_path):
    tok = CharTokenizer.from_text(TEXT)
    ids = tok.encode(TEXT)
    assert tok.decode(ids) == TEXT
    assert len(ids) == len(TEXT)
    assert tok.vocab_size == len(set(TEXT))
    assert all(0 <= i < tok.vocab_size for i in ids)

    tok.save(tmp_path / "meta.json")
    tok2 = CharTokenizer.load(tmp_path / "meta.json")
    assert tok2.chars == tok.chars
    assert tok2.decode(tok.encode(TEXT)) == TEXT

    with pytest.raises(KeyError):  # character never seen in the corpus
        tok.encode("z~")


CORPUS = "the cat sat on the mat. the dog sat on the log. " * 50


def test_bpe_trains_sensible_merges_and_roundtrips(tmp_path):
    tok = BPETokenizer.train(CORPUS, vocab_size=300)
    # Only a handful of distinct words: training stops early once every chunk is a single token.
    assert 256 < tok.vocab_size < 300
    assert b" the" in tok.tokens and b" sat" in tok.tokens  # frequent words became single tokens
    assert len(tok.encode(CORPUS)) < len(CORPUS.encode()) / 3  # real compression

    # Byte-level: text never seen in training (other scripts, emoji, odd whitespace) still round-trips.
    for s in ["the cat", "नमस्ते दुनिया", "emoji 🙂👍🏽", "tabs\tand\n\n  spaces  ", "", "MiXeD 123,456.78!"]:
        assert tok.decode(tok.encode(s)) == s

    tok.save(tmp_path / "bpe.json")
    tok2 = BPETokenizer.load(tmp_path / "bpe.json")
    assert tok2.tokens == tok.tokens and tok2.encode(CORPUS) == tok.encode(CORPUS)


def test_our_bpe_encoder_with_gpt2_merges_matches_tiktoken():
    text = "Hello world! It's a test of GPT-2's tokenizer:   spaces,\n\nnewlines, 3.14159, नमस्ते, 🙂."
    ours = BPETokenizer.from_tiktoken("gpt2")
    ref = tiktoken.get_encoding("gpt2")
    assert ours.encode(text) == ref.encode(text)
    assert ours.decode(ref.encode(text)) == text
