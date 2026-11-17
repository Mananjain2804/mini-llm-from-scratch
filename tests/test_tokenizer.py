import pytest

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
