"""A very small decoder-only transformer (about 0.5M parameters)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tasks import ANSWER_LEN, EOS, PROMPT_LEN, VOCAB


class Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    def __init__(self, d: int = 128, layers: int = 3, heads: int = 4):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(PROMPT_LEN + ANSWER_LEN, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, VOCAB)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln(x))

    def answer_logits(self, prompts: torch.Tensor, answers: torch.Tensor) -> torch.Tensor:
        """Teacher-forced logits for each of the ANSWER_LEN answer positions."""
        ids = torch.cat([prompts, answers[:, :-1]], dim=1)
        return self(ids)[:, PROMPT_LEN - 1:]

    @torch.no_grad()
    def generate(self, prompts: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        """Sample ANSWER_LEN tokens. temperature=0 means greedy decoding."""
        ids = prompts
        for _ in range(ANSWER_LEN):
            logits = self(ids)[:, -1]
            if temperature == 0:
                nxt = logits.argmax(-1)
            else:
                nxt = torch.multinomial(F.softmax(logits / temperature, -1), 1).squeeze(1)
            ids = torch.cat([ids, nxt[:, None]], dim=1)
        return ids[:, PROMPT_LEN:]


def live_token_mask(generated: torch.Tensor) -> torch.Tensor:
    """True for tokens up to and including the first EOS (all True if no EOS)."""
    after_eos = (generated == EOS).cumsum(-1) - (generated == EOS).long()
    return after_eos == 0
