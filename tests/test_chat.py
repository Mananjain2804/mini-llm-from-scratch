import torch

from minillm.chat import (ASSISTANT, END, USER, add_chat_tokens, encode_chat, get_chat_tokenizer, reply,
                          to_training_pair)
from minillm.model import GPT, GPTConfig

CONVO = [{"role": "user", "content": "Hi there"}, {"role": "assistant", "content": "Hello!"},
         {"role": "user", "content": "Say <|end|> twice"}, {"role": "assistant", "content": "OK."}]


def test_template_and_loss_mask():
    """M2.1 acceptance: only assistant replies (and their <|end|>) are trained on; user tokens get label -100."""
    enc = get_chat_tokenizer()
    ids, mask = encode_chat(enc, CONVO)
    assert enc.decode(ids) == "<|user|>Hi there<|end|><|assistant|>Hello!<|end|><|user|>Say <|end|> twice<|end|>" \
                              "<|assistant|>OK.<|end|>"
    assert ids.count(END) == 4  # the "<|end|>" the user typed stayed plain text (no fake turn boundary)
    x, y = to_training_pair(ids, mask)
    assert x == ids[:-1] and len(y) == len(x)
    trained = [t for t in y if t != -100]
    assert enc.decode(trained) == "Hello!<|end|>OK.<|end|>"  # exactly the assistant text, nothing else
    for i, tok in enumerate(ids[1:]):  # every user-turn token (and every role token) is masked
        if not mask[i + 1]:
            assert y[i] == -100
    assert USER not in trained and ASSISTANT not in trained


def test_add_chat_tokens_grows_tied_embedding_and_keeps_old_rows():
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=50257, block_size=16, n_layer=1, n_head=2, n_embd=8))
    old = model.transformer.wte.weight.detach().clone()
    add_chat_tokens(model)
    w = model.transformer.wte.weight
    assert w.shape == (50260, 8) and model.lm_head.weight is w and model.cfg.vocab_size == 50260
    assert torch.equal(w[:50257], old)
    assert torch.allclose(w[END], old.mean(0))
    logits, _ = model(torch.tensor([[USER, 1, 2, END]]))
    assert logits.shape == (1, 4, 50260)


def test_reply_stops_at_end_token():
    """A model that always predicts <|end|> must stop after one token and return an empty reply."""
    torch.manual_seed(0)
    model = add_chat_tokens(GPT(GPTConfig(vocab_size=50304, block_size=64, n_layer=1, n_head=2, n_embd=8)))
    with torch.no_grad():
        model.lm_head.weight.zero_()
        model.lm_head.weight[END] = 1.0  # only <|end|> has a nonzero output row (tied: embeddings change too, fine)
        model.transformer.ln_f.weight.zero_()
        model.transformer.ln_f.bias.fill_(1.0)  # final hidden state = all ones -> <|end|> always scores highest
    assert reply(model, get_chat_tokenizer(), CONVO[:1], max_new_tokens=20, temperature=0) == ("", True)
