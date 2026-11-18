"""M2.1 — Chat format: special tokens, the chat template, loss masking, and generating a reply.

A conversation is laid out as one token sequence:

    <|user|>What is 2+2?<|end|><|assistant|>4.<|end|><|user|>...<|end|><|assistant|>

The role tokens tell the model who is speaking; <|end|> marks the end of a turn, so at inference we stop
generating when the model emits it. These three tokens get IDs 50257-50259, the first IDs after GPT-2's
50,257 (50256 is <|endoftext|>). Our own pretrained models already have rows for them (vocab padded to 50,304);
OpenAI's GPT-2 has exactly 50,257 rows, so `add_chat_tokens` grows its embedding.

Message text is always encoded with `encode_ordinary`: if a user *types* "<|end|>", it stays plain text and can't
fake a turn boundary. Special tokens only ever come from this template.
"""

import tiktoken
import torch
import torch.nn as nn

USER, ASSISTANT, END = 50257, 50258, 50259
CHAT_VOCAB = 50260  # minimum vocab size that holds the chat tokens


def get_chat_tokenizer():
    """GPT-2's BPE plus the three chat tokens (so decode() can print them)."""
    base = tiktoken.get_encoding("gpt2")
    special = {**base._special_tokens, "<|user|>": USER, "<|assistant|>": ASSISTANT, "<|end|>": END}
    return tiktoken.Encoding("gpt2_chat", pat_str=base._pat_str, mergeable_ranks=base._mergeable_ranks,
                             special_tokens=special)


def encode_chat(enc, messages):
    """messages: [{"role": "user" | "assistant", "content": str}, ...] -> (ids, train_mask).

    train_mask is 1 on the tokens the model should learn to produce: each assistant reply and its <|end|>.
    User turns and role tokens are context only (we supply them at inference, the model never has to write them).
    """
    ids, mask = [], []
    for m in messages:
        role = {"user": USER, "assistant": ASSISTANT}[m["role"]]
        body = enc.encode_ordinary(m["content"]) + [END]
        ids += [role] + body
        mask += [0] + [int(m["role"] == "assistant")] * len(body)
    return ids, mask


def to_training_pair(ids, mask):
    """(ids, mask) -> (x, y) for the model: y[t] is the token after x[t], or -100 (ignored) where mask is 0."""
    x = ids[:-1]
    y = [t if m else -100 for t, m in zip(ids[1:], mask[1:])]
    return x, y


def add_chat_tokens(model):
    """Prepare a *base* model for chat: make room for the chat tokens, then start each one at the mean of
    the real token embeddings ("an average token") instead of a random or never-trained vector, which could
    produce huge or meaningless logits. Don't call this on a model that was already fine-tuned for chat:
    it would erase what those rows learned."""
    old = model.transformer.wte.weight
    if old.size(0) < CHAT_VOCAB:  # OpenAI's GPT-2: tied embedding/lm_head has exactly 50,257 rows
        new = nn.Embedding(CHAT_VOCAB, old.size(1)).to(old.device, old.dtype)
        with torch.no_grad():
            new.weight[: old.size(0)] = old
        model.transformer.wte = new
        model.lm_head.weight = new.weight  # keep them tied
        model.cfg.vocab_size = CHAT_VOCAB
    with torch.no_grad():
        w = model.transformer.wte.weight
        w[[USER, ASSISTANT, END]] = w[:USER].mean(0)
    return model


def load_chat_model(init_from, device="cpu"):
    """'gpt2' (OpenAI's weights) or a checkpoint path -> (model, stage). stage: 'base', 'sft' or 'dpo'.
    Base models get the chat tokens added; fine-tuned ones are loaded as they are."""
    from minillm.model import GPT, GPTConfig
    from minillm.utils import load_checkpoint

    if init_from.startswith("gpt2"):
        model, stage = GPT.from_pretrained(init_from), "base"
    else:
        ck = load_checkpoint(init_from)
        assert ck["config"]["tokenizer"] == "gpt2", "chat models need a GPT-2-tokenizer base"
        model = GPT(GPTConfig.from_dict(ck["config"]))
        model.load_state_dict(ck["model"])
        stage = ck["config"].get("stage", "base")
    if stage == "base":
        add_chat_tokens(model)
    return model.to(device), stage


@torch.no_grad()
def reply(model, enc, messages, max_new_tokens=256, temperature=0.7, top_k=50, top_p=None):
    """Generate the assistant's next turn for a conversation that ends with a user message.
    Returns (text, ended): ended = the model closed its turn with <|end|> (instead of hitting max_new_tokens)."""
    device = next(model.parameters()).device
    prompt = encode_chat(enc, messages)[0] + [ASSISTANT]
    idx = torch.tensor([prompt], device=device)
    out = model.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k, top_p=top_p,
                         stop_token=END)[0, len(prompt):].tolist()
    ended = bool(out) and out[-1] == END
    if ended:
        out = out[:-1]
    return enc.decode([t for t in out if t < enc.n_vocab]).strip(), ended
