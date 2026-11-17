import math

import pytest
import torch

from minillm.model import GPT, GPTConfig

TINY = dict(vocab_size=20, block_size=16, n_layer=2, n_head=2, n_embd=32)


def tiny(**kw):
    torch.manual_seed(0)
    return GPT(GPTConfig(**{**TINY, **kw})).eval()


def test_shapes_init_loss_and_param_count():
    m = tiny()
    x = torch.randint(0, 20, (3, 16))
    # Targets independent of x. (Using y = x would score *below* ln(V): with tied embeddings a token's
    # own embedding sits in the residual stream and gives its own ID a head start.)
    logits, loss = m(x, torch.randint(0, 20, (3, 16)))
    assert logits.shape == (3, 16, 20) and loss.shape == ()
    assert abs(loss.item() - math.log(20)) < 0.2  # small init -> near-uniform predictions
    assert m.lm_head.weight is m.transformer.wte.weight  # tied
    assert m.num_params() == sum(p.numel() for p in m.parameters())
    assert m.num_params(non_embedding=True) == m.num_params() - 16 * 32


@pytest.mark.parametrize("use_flash", [False, True])
def test_causal_mask_future_tokens_dont_change_past_logits(use_flash):
    m = tiny(use_flash=use_flash)
    x = torch.randint(0, 20, (2, 16))
    x2 = x.clone()
    x2[:, 10:] = (x2[:, 10:] + 1) % 20  # change only positions 10..15
    a, _ = m(x)
    b, _ = m(x2)
    assert torch.allclose(a[:, :10], b[:, :10], atol=1e-6)  # past unaffected
    assert not torch.allclose(a[:, 10:], b[:, 10:])  # future did change


def test_flash_and_manual_attention_agree():
    x = torch.randint(0, 20, (2, 16))
    assert torch.allclose(tiny(use_flash=True)(x)[0], tiny(use_flash=False)(x)[0], atol=1e-5)


def test_can_overfit_a_single_batch():
    m = tiny().train()
    x = torch.randint(0, 20, (4, 16))
    y = torch.randint(0, 20, (4, 16))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(300):
        _, loss = m(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.05, loss.item()


def test_generate_and_sampling_filters():
    m = tiny()
    start = torch.zeros((2, 1), dtype=torch.long)
    out = m.generate(start, 30)  # longer than block_size -> exercises context cropping
    assert out.shape == (2, 31) and int(out.max()) < 20
    greedy = m.generate(start, 10, temperature=0)
    torch.manual_seed(1)
    assert torch.equal(m.generate(start, 10, top_k=1), greedy)  # top-1 == greedy
    assert torch.equal(m.generate(start, 10, top_p=1e-9), greedy)  # tiny nucleus == greedy
