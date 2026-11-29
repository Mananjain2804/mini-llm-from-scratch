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


def test_benchmark_scoring_on_hand_made_examples():
    """Multiple-choice (ARC-Easy) and last-word (LAMBADA) scoring where the right answer is obvious to GPT-2."""
    import tiktoken

    from minillm.eval import lambada, multiple_choice
    from minillm.model import GPT

    model, enc, no_ctx = GPT.from_pretrained("gpt2").eval(), tiktoken.get_encoding("gpt2"), torch.no_grad()
    mc = [("The capital of France is", ["banana purple sideways.", "a 1997 lawnmower.", "Paris.", "the of and to."], 2)]
    assert multiple_choice(model, enc, mc, "cpu", no_ctx) == (1.0, 1.0, 1)
    counting = "one, two, three, four, five, six, seven, eight, nine,"
    acc, ppl, n = lambada(model, enc, [counting + " ten", counting + " banana"], "cpu", no_ctx)
    assert n == 2 and acc == 0.5  # greedy says " ten", never " banana"
    assert ppl > 1


def test_scoring_crops_contexts_longer_than_the_model():
    """A context longer than block_size is cut from the left; the continuation is still fully scored."""
    from minillm.eval import score_continuations
    from minillm.model import GPT, GPTConfig

    model = GPT(GPTConfig(vocab_size=50, block_size=8, n_layer=1, n_head=2, n_embd=16)).eval()
    loss, count, greedy = score_continuations(model, list(range(20)), [[1, 2, 3], [4]], "cpu", torch.no_grad())
    assert count.tolist() == [3, 1] and loss.shape == greedy.shape == (2,) and (loss > 0).all()


def test_hf_adapter_matches_our_gpt2():
    """eval's hf: path (any Hugging Face LM) gives the same loss, logits and token ids as our own GPT-2 loader."""
    import tiktoken

    from minillm.eval import HFModel
    from minillm.model import GPT

    hf, ours = HFModel("gpt2").eval(), GPT.from_pretrained("gpt2").eval()
    torch.manual_seed(0)
    x, y = torch.randint(0, 50257, (2, 2, 32))
    with torch.no_grad():
        (la, a), (lb, b) = hf(x, y), ours(x, y)
    assert torch.allclose(la, lb, atol=1e-3) and abs(a.item() - b.item()) < 1e-4
    assert hf.cfg.block_size == 1024 and hf.num_params() == ours.num_params()
    s = "Question: Which gas do plants take in?\nAnswer: carbon dioxide"
    assert hf.encode(s) == tiktoken.get_encoding("gpt2").encode(s)
