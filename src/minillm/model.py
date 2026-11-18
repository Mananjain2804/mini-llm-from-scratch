"""M0.4 — A GPT (decoder-only transformer) language model, written from scratch.
M1.4 adds optional modern upgrades (RoPE, RMSNorm, SwiGLU, GQA, QK-norm) as config switches;
the defaults are exactly GPT-2.

Shape notation used in comments:
  B = batch size, T = sequence length (time), C = n_embd (channels / model width),
  nh = n_head, hs = head size = C // nh, V = vocab size.

Big picture (one forward pass):
  token IDs (B,T)
    -> token embedding + position embedding        (B,T,C)   "what is this token, where is it"
    -> n_layer x Block:                                       each block = attention + MLP, with residuals
         x = x + Attention(LayerNorm(x))                      tokens exchange information
         x = x + MLP(LayerNorm(x))                            each token "thinks" on its own
    -> final LayerNorm -> lm_head                    (B,T,V)   scores for the next token at every position

Parameter names deliberately match OpenAI's GPT-2 checkpoints (transformer.wte, h.0.attn.c_attn, ...)
so M1.5 can load the real GPT-2 weights into this exact code as a correctness check.
"""

import math
from dataclasses import dataclass, fields

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 50304  # GPT-2's 50257 rounded up to a multiple of 64 (faster GPU kernels)
    block_size: int = 1024  # max context length (number of positions the model can see)
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0  # 0 for pretraining big models; ~0.2 helps small models on tiny data
    bias: bool = True  # GPT-2 uses biases in Linear layers and LayerNorms
    use_flash: bool = True  # fused attention kernel (same math as the manual version, much faster)
    # --- M1.4 architecture switches (defaults = GPT-2) ---
    pos_emb: str = "learned"  # "learned" (GPT-2) | "rope" (rotary, Llama-style)
    norm: str = "layernorm"  # "layernorm" (GPT-2) | "rmsnorm"
    mlp: str = "gelu"  # "gelu" (GPT-2) | "swiglu"
    n_kv_head: int = 0  # grouped-query attention: number of key/value heads; 0 = same as n_head (standard MHA)
    qk_norm: bool = False  # RMS-normalize queries and keys per head before attention

    @classmethod
    def from_dict(cls, d):
        """Build from a (larger) config dict, ignoring keys that aren't model settings."""
        return cls(**{f.name: d[f.name] for f in fields(cls) if f.name in d})


def make_norm(cfg, dim=None):
    """LayerNorm: subtract the mean, divide by std, then learned scale + shift (GPT-2).
    RMSNorm: only divide by the root-mean-square, then learned scale. No mean, no shift: cheaper, and in
    practice just as good. Used by Llama, Mistral, Qwen, Gemma."""
    dim = dim or cfg.n_embd
    if cfg.norm == "rmsnorm":
        return nn.RMSNorm(dim, eps=1e-5)
    return nn.LayerNorm(dim, bias=cfg.bias)


def rope_cos_sin(T, hs, base=10000.0, device=None):
    """Precompute RoPE rotation angles: position t, frequency pair i -> angle t / base^(2i/hs). Returns (T, hs/2) x2."""
    inv_freq = 1.0 / (base ** (torch.arange(0, hs, 2, device=device).float() / hs))
    angles = torch.outer(torch.arange(T, device=device).float(), inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """Rotary position embedding (RoPE). x: (B, nh, T, hs).

    Treat each head vector as hs/2 pairs of numbers (2D points) and rotate pair i at position t by angle
    t * freq_i. After rotating both q and k, their dot product depends only on the *relative* distance
    between the two positions (rotations by a and b leave an angle of a - b between them), which is what
    attention actually cares about. No learned position table, and it generalizes better to new lengths.
    """
    x1, x2 = x.chunk(2, dim=-1)  # first half / second half of each head vector form the pairs
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).type_as(x)


class CausalSelfAttention(nn.Module):
    """Multi-head *causal* self-attention: each token gathers information from itself and earlier tokens.

    Every token emits three vectors:
      query q  "what am I looking for?"
      key   k  "what do I contain?"
      value v  "what do I pass on if you attend to me?"
    Token t's output = weighted average of the values of tokens 0..t, weights = softmax(q_t · k_j / sqrt(hs)).
    "Causal" = token t may NOT look at tokens after t; otherwise predicting the next token would be cheating.
    "Multi-head" = do this nh times in parallel on smaller hs-sized slices, so different heads can track
    different relationships (e.g. one follows syntax, another the previous speaker's name).
    """

    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head or cfg.n_head
        assert cfg.n_head % self.n_kv_head == 0, "n_head must be a multiple of n_kv_head"
        self.hs = cfg.n_embd // cfg.n_head
        self.use_flash = cfg.use_flash
        self.dropout = cfg.dropout
        # q, k, v in one matmul. With GQA, k and v have fewer heads than q (smaller output).
        self.c_attn = nn.Linear(cfg.n_embd, cfg.n_embd + 2 * self.n_kv_head * self.hs, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)  # mixes the heads back together
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        # QK-norm: normalizing q and k bounds the attention scores, so softmax can't saturate from a few
        # huge logits (a known source of loss spikes in large/long training runs).
        self.q_norm = make_norm(cfg, self.hs) if cfg.qk_norm else nn.Identity()
        self.k_norm = make_norm(cfg, self.hs) if cfg.qk_norm else nn.Identity()

    def forward(self, x, rope=None):
        B, T, C = x.shape
        kv_dim = self.n_kv_head * self.hs
        q, k, v = self.c_attn(x).split([C, kv_dim, kv_dim], dim=2)
        # Split into heads and move heads next to batch: (B,T,heads*hs) -> (B,heads,T,hs).
        q = q.view(B, T, self.n_head, self.hs).transpose(1, 2)
        k = k.view(B, T, self.n_kv_head, self.hs).transpose(1, 2)
        v = v.view(B, T, self.n_kv_head, self.hs).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        if self.n_kv_head != self.n_head:
            # Grouped-query attention: each k/v head is shared by a group of query heads. Fewer k/v heads =
            # a smaller KV cache at inference time (memory per generated token), at a small quality cost.
            k = k.repeat_interleave(self.n_head // self.n_kv_head, dim=1)
            v = v.repeat_interleave(self.n_head // self.n_kv_head, dim=1)

        if self.use_flash:
            # PyTorch's fused kernel: identical result to the manual branch, but never materializes
            # the (T,T) attention matrix in memory -> faster and far less memory for long contexts.
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
            )
        else:
            # 1) Similarity of every query with every key: (B,nh,T,hs) @ (B,nh,hs,T) -> (B,nh,T,T).
            #    Divide by sqrt(hs) so scores don't grow with head size (big scores -> softmax saturates
            #    to one-hot -> vanishing gradients).
            att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))
            # 2) Causal mask: position t must not see j > t. Set those scores to -inf so softmax gives 0.
            future = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(diagonal=1)
            att = att.masked_fill(future, float("-inf"))
            # 3) Scores -> weights that sum to 1 over the visible tokens.
            att = self.attn_dropout(F.softmax(att, dim=-1))
            # 4) Weighted average of values: (B,nh,T,T) @ (B,nh,T,hs) -> (B,nh,T,hs).
            y = att @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)  # concatenate heads back: (B,T,C)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    """Position-wise feed-forward network: expand to 4C, apply GELU, project back to C.

    Attention moves information *between* tokens; the MLP processes each token *on its own*.
    Most of a transformer's parameters (and much of its "knowledge") live here.
    GELU is a smooth version of ReLU; GPT-2 used the tanh approximation, so we do too (needed to match
    GPT-2's logits exactly in M1.5).
    """

    def __init__(self, cfg):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(F.gelu(self.c_fc(x), approximate="tanh")))


class SwiGLU(nn.Module):
    """Gated MLP (Llama, Mistral, Qwen...): out = W_down( SiLU(W_gate x) * (W_up x) ).

    The gate branch decides, per hidden unit, how much of the "up" branch passes through, which is more
    expressive than a plain activation. It has 3 weight matrices instead of 2, so the hidden size is 8/3·C
    instead of 4·C to keep the parameter count (and compute) the same as the GELU MLP.
    """

    def __init__(self, cfg):
        super().__init__()
        hidden = 8 * math.ceil(8 * cfg.n_embd / 3 / 8)  # ~8/3·C, rounded up to a multiple of 8
        self.c_fc = nn.Linear(cfg.n_embd, 2 * hidden, bias=cfg.bias)  # gate and up projections, fused
        self.c_proj = nn.Linear(hidden, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        gate, up = self.c_fc(x).chunk(2, dim=-1)
        return self.dropout(self.c_proj(F.silu(gate) * up))


class Block(nn.Module):
    """One transformer layer, *pre-norm* style: normalize -> sublayer -> add back (residual).

    Residual connection (`x = x + f(x)`): each sublayer only learns a *correction* to x, and gradients can
    flow straight down the "+" path to early layers. This is what makes deep networks trainable.
    Pre-norm (LayerNorm before each sublayer, as in GPT-2) keeps that residual path clean and is more
    stable than the original transformer's post-norm.
    """

    def __init__(self, cfg):
        super().__init__()
        self.ln_1 = make_norm(cfg)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = make_norm(cfg)
        self.mlp = SwiGLU(cfg) if cfg.mlp == "swiglu" else MLP(cfg)

    def forward(self, x, rope=None):
        x = x + self.attn(self.ln_1(x), rope)
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        layers = dict(
            wte=nn.Embedding(cfg.vocab_size, cfg.n_embd),  # token embedding: ID -> vector
            drop=nn.Dropout(cfg.dropout),
            h=nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer)),
            ln_f=make_norm(cfg),
        )
        if cfg.pos_emb == "learned":
            layers["wpe"] = nn.Embedding(cfg.block_size, cfg.n_embd)  # learned position embedding: 0..T-1 -> vector
        self.transformer = nn.ModuleDict(layers)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # Weight tying: the input embedding (ID -> vector) and output layer (vector -> score per ID) share
        # one matrix. Both encode "what each token means", so sharing saves V*C params (38M at 124M scale)
        # and usually helps a little.
        self.lm_head.weight = self.transformer.wte.weight

        # GPT-2 initialization: small normal weights (std 0.02), zero biases...
        self.apply(self._init_weights)
        # ...and residual-output projections scaled down by 1/sqrt(2 * n_layer). Each layer adds 2 outputs
        # (attn + mlp) onto the residual stream; without scaling, its variance grows with depth.
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @classmethod
    def from_pretrained(cls, name="gpt2"):
        """Load OpenAI's released GPT-2 weights (via Hugging Face) into OUR model class.

        If our implementation is right, it must reproduce GPT-2's outputs exactly (tested in test_eval.py).
        OpenAI's code stored the four big matmul weights as "Conv1D" (shape in x out), while nn.Linear stores
        (out x in), so those get transposed. Everything else maps 1:1 because we used the same names.
        """
        from transformers import GPT2LMHeadModel

        n_layer, n_head, n_embd = {"gpt2": (12, 12, 768), "gpt2-medium": (24, 16, 1024),
                                   "gpt2-large": (36, 20, 1280), "gpt2-xl": (48, 25, 1600)}[name]
        model = cls(GPTConfig(vocab_size=50257, block_size=1024, n_layer=n_layer, n_head=n_head, n_embd=n_embd))
        theirs = GPT2LMHeadModel.from_pretrained(name).state_dict()
        transposed = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if k == "lm_head.weight":
                    continue  # tied to transformer.wte.weight, already copied
                src = theirs[k].t() if k.endswith(transposed) else theirs[k]
                assert src.shape == v.shape, (k, src.shape, v.shape)
                v.copy_(src)
        return model

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def num_params(self, non_embedding=False):
        """Count parameters (the tied embedding/lm_head matrix is counted once).

        non_embedding=True excludes the position embedding, the convention for reporting model size,
        since it doesn't scale with depth/width the way the rest does.
        """
        n = sum(p.numel() for p in self.parameters())
        if non_embedding and "wpe" in self.transformer:
            n -= self.transformer.wpe.weight.numel()
        return n

    def flops_per_token(self, T):
        """Training FLOPs per token (forward + backward), from the PaLM paper's appendix B.

        6 * params: each weight does one multiply-add (2 FLOPs) per token forward, and backward costs ~2x
        forward. Attention adds 12 * n_layer * n_embd * T for the q·k and att·v matmuls over T positions.
        """
        c = self.cfg
        return 6 * self.num_params(non_embedding=True) + 12 * c.n_layer * c.n_embd * T

    def forward(self, idx, targets=None):
        """idx: (B,T) token IDs. targets: optional (B,T) next-token IDs; -100 = ignore that position."""
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequence length {T} > block_size {self.cfg.block_size}"
        x = self.transformer.wte(idx)  # (B,T,C)
        rope = None
        if self.cfg.pos_emb == "rope":
            rope = rope_cos_sin(T, self.cfg.n_embd // self.cfg.n_head, device=idx.device)
        else:
            x = x + self.transformer.wpe(torch.arange(T, device=idx.device))
        x = self.transformer.drop(x)
        for block in self.transformer.h:
            x = block(x, rope)
        logits = self.lm_head(self.transformer.ln_f(x))  # (B,T,V)

        loss = None
        if targets is not None:
            # ignore_index=-100 lets later phases (SFT) mask out positions that shouldn't be trained on.
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None, stop_token=None):
        """Autoregressively append up to `max_new_tokens` sampled tokens to idx (B,T).
        stop_token: stop early once every row has just produced it (e.g. <|end|> in chat, M2.1).

        temperature: divides the logits. <1 = sharper, safer text; >1 = more random; 0 = always pick the top token.
        top_k:       sample only among the k most likely tokens.
        top_p:       "nucleus" sampling — sample only among the smallest set of tokens whose probabilities
                     sum to >= p. Adapts to the model's confidence, unlike a fixed k.
        Both filters cut off the long tail of unlikely tokens, which is where gibberish comes from.
        """
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.block_size :])  # crop to the context the model can see
            logits = logits[:, -1, :]  # only the last position predicts the *next* token: (B,V)
            if temperature == 0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                if top_p is not None:
                    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                    probs = F.softmax(sorted_logits, dim=-1)
                    # Drop a token if the tokens ranked above it already reach p (the top one is always kept).
                    drop = (probs.cumsum(dim=-1) - probs) >= top_p
                    sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
                    logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
                next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            if stop_token is not None and (next_id == stop_token).all():
                break
        return idx
