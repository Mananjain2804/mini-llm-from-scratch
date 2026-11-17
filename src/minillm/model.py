"""M0.4 — A GPT (decoder-only transformer) language model, written from scratch.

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

    @classmethod
    def from_dict(cls, d):
        """Build from a (larger) config dict, ignoring keys that aren't model settings."""
        return cls(**{f.name: d[f.name] for f in fields(cls) if f.name in d})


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
        self.use_flash = cfg.use_flash
        self.dropout = cfg.dropout
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)  # q, k, v in one matmul
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)  # mixes the heads back together
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)  # each (B,T,C)
        # Split C into nh heads of size hs and move heads next to batch: (B,T,C) -> (B,nh,T,hs).
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))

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


class Block(nn.Module):
    """One transformer layer, *pre-norm* style: normalize -> sublayer -> add back (residual).

    Residual connection (`x = x + f(x)`): each sublayer only learns a *correction* to x, and gradients can
    flow straight down the "+" path to early layers. This is what makes deep networks trainable.
    Pre-norm (LayerNorm before each sublayer, as in GPT-2) keeps that residual path clean and is more
    stable than the original transformer's post-norm.
    """

    def __init__(self, cfg):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(cfg.vocab_size, cfg.n_embd),  # token embedding: ID -> vector
                wpe=nn.Embedding(cfg.block_size, cfg.n_embd),  # learned position embedding: 0..T-1 -> vector
                drop=nn.Dropout(cfg.dropout),
                h=nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer)),
                ln_f=nn.LayerNorm(cfg.n_embd, bias=cfg.bias),
            )
        )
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
        return n - self.transformer.wpe.weight.numel() if non_embedding else n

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
        pos = torch.arange(T, device=idx.device)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))  # (B,T,C)
        for block in self.transformer.h:
            x = block(x)
        logits = self.lm_head(self.transformer.ln_f(x))  # (B,T,V)

        loss = None
        if targets is not None:
            # ignore_index=-100 lets later phases (SFT) mask out positions that shouldn't be trained on.
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None):
        """Autoregressively append `max_new_tokens` sampled tokens to idx (B,T).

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
        return idx
