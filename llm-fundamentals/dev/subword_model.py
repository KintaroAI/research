"""Causal text reader with tied, disjoint slices for text, requests and codes."""
import math

import torch
from torch import nn
from torch.nn import functional as F

WORDS, REQUESTS, CODES = 10000, 2, 4096
FIRST = WORDS+REQUESTS
SIZE = FIRST+CODES
WIDTH = 256


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.in_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3*width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 4*width), nn.GELU(), nn.Linear(4*width, width))

    def forward(self, x, rot):
        b, n, d = x.shape
        q, k, v = self.qkv(self.in_norm(x)).view(b, n, 3, d//64, 64).transpose(1, 3).unbind(2)
        c, s = rot

        def normalize_rotate(t):
            a, b = F.rms_norm(t.float(), (64,), eps=1e-6).chunk(2, dim=-1)
            return torch.cat((a*c - b*s, a*s + b*c), -1).to(v.dtype)

        h = F.scaled_dot_product_attention(normalize_rotate(q), normalize_rotate(k), v,
                                           is_causal=True)
        x = x + self.proj(h.transpose(1, 2).reshape_as(x))
        return x + self.ff(self.ff_norm(x))


class Reader(nn.Module):
    def __init__(self, width=WIDTH, layers=4):
        super().__init__()
        self.table = nn.Embedding(SIZE, width)
        self.layers = nn.ModuleList(Block(width) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        freq = torch.arange(1024)[:, None] * 10000.**(-torch.arange(32)/32)
        self.register_buffer('rot', torch.stack((freq.cos(), freq.sin())), persistent=False)
        nn.init.normal_(self.table.weight, std=.02)
        for layer in self.layers:
            for linear in (layer.qkv, layer.proj, layer.ff[0], layer.ff[2]):
                sigma = .02 / (math.sqrt(2*layers) if linear in (layer.proj, layer.ff[2]) else 1)
                nn.init.normal_(linear.weight, std=sigma)
                if linear.bias is not None:
                    nn.init.zeros_(linear.bias)

    def hidden(self, states):
        r = self.rot[:, :states.size(1)]
        for layer in self.layers:
            states = layer(states, r)
        return self.norm(states)

    def read(self, h):
        return F.linear(h, self.table.weight[:WORDS])

    def forward(self, ids, select=None):
        h = self.hidden(self.table(ids))
        return self.read(h if select is None else h[select])
