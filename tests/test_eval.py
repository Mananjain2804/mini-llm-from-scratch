import pytest
import torch

transformers = pytest.importorskip("transformers")


def test_gpt2_weights_in_our_model_match_huggingface_logits():
    """The strongest correctness check of model.py: with OpenAI's weights, our code == the reference implementation.
    (Downloads GPT-2 124M, ~550 MB, on first run; cached afterwards.)"""
    from minillm.model import GPT

    ours = GPT.from_pretrained("gpt2").eval()
    ref = transformers.GPT2LMHeadModel.from_pretrained("gpt2").eval()
    torch.manual_seed(0)
    x = torch.randint(0, 50257, (2, 64))
    with torch.no_grad():
        a = ours(x)[0]
        b = ref(x).logits
    assert a.shape == b.shape == (2, 64, 50257)
    assert torch.allclose(a, b, atol=1e-3), (a - b).abs().max()
    assert ours.num_params() == 124_439_808


def test_hellaswag_scoring_prefers_the_likely_ending(tmp_path):
    """Scoring logic on a hand-made example where one ending is the obvious continuation."""
    import json

    import tiktoken

    from minillm.eval import hellaswag
    from minillm.model import GPT

    ex = {"ctx": "The capital of France is", "label": 2,
          "endings": ["banana purple sideways.", "a 1997 lawnmower.", "Paris.", "the of and to."]}
    path = tmp_path / "hs.jsonl"
    path.write_text(json.dumps(ex) + "\n")
    model = GPT.from_pretrained("gpt2").eval()
    acc, acc_norm, n = hellaswag(model, tiktoken.get_encoding("gpt2"), path, 0, "cpu", torch.no_grad())
    assert n == 1 and acc == 1.0 and acc_norm == 1.0
