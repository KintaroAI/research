"""F143. A byte Transformer with packed projections and causal block trees."""
from functools import lru_cache
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

ARMS = ('Dense', 'Small', 'Tree', 'Fixed', 'Random', 'Local', 'Cross')
BLOCK = 128
HEAD = 64


class Projection(nn.Module):
    """Weight storage is G × (input/G) × (output/G), without masked entries."""
    def __init__(self, inputs, outputs, groups):
        super().__init__()
        assert inputs % groups == outputs % groups == 0
        bound = (inputs//groups)**-.5
        self.weight = nn.Parameter(torch.empty(groups, inputs//groups, outputs//groups))
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x):
        g, n, m = self.weight.shape
        if g == 1:
            return x @ self.weight[0]
        a = x.reshape(-1, g, n).transpose(0, 1)
        return torch.bmm(a, self.weight).transpose(0, 1).reshape(*x.shape[:-1], g*m)


@lru_cache(maxsize=32)
def intervals(blocks, device):
    """Half-open intervals, measured in blocks. Do not include the previous block."""
    levels = (blocks-1).bit_length()
    i = torch.arange(blocks, device=device)[:, None]
    end = (i - 2**torch.arange(levels+1, device=device)).clamp_min(0)
    hi, lo = end[:, :-1], end[:, 1:]
    return hi, lo, (hi-lo).clamp_min(1)


def remote(kv, enabled):
    # B, blocks, block size, heads, K/V, head dim
    b, m, _, *tail = kv.shape
    hi, lo, length = intervals(m, kv.device)
    if not enabled:
        return kv.new_zeros(b, m, hi.size(1), *tail)
    dtype = torch.float64 if kv.dtype == torch.float64 else torch.float32
    means = kv.mean(dim=2, dtype=dtype)
    prefix = torch.cat([means.new_zeros(b, 1, *tail), means.cumsum(dim=1)], 1)
    sums = prefix[:, hi] - prefix[:, lo]
    return (sums / length[None, :, :, None, None, None]).to(kv.dtype)


def attend(qkv, kind, block=BLOCK):
    """Input [batch, T, heads, 3, head width]. Output [batch, T, D]."""
    b, t, h, _, d = qkv.shape
    if kind == 'dense':
        q, k, v = qkv.transpose(1, 2).unbind(3)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    else:
        if t % block:
            raise ValueError("pad the right edge to a complete block")
        m = t//block
        x = qkv.reshape(b, m, block, h, 3, d)
        q = x[..., 0, :].reshape(b*m, block, h, d).transpose(1, 2)
        kv = x[..., 1:, :]
        previous = torch.cat([torch.zeros_like(kv[:, :1]), kv[:, :-1]], dim=1)
        packed = torch.cat([remote(kv, kind == 'tree'), previous, kv], dim=2)
        k, v = packed.flatten(0, 1).transpose(1, 2).unbind(3)
        # Only the small right-aligned rectangular blocks participate in SDPA.
        bias = causal_lower_right(block, k.size(2))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
    return y.transpose(1, 2).reshape(b, t, h*d)


class Layer(nn.Module):
    def __init__(self, width, groups):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv = Projection(width, 3*width, groups)
        self.out = Projection(width, width, groups)
        self.up = Projection(width, 4*width, groups)
        self.down = Projection(4*width, width, groups)

    def forward(self, x, kind):
        qkv = self.qkv(self.norm1(x)).unflatten(-1, (-1, 3, HEAD))
        x = x + self.out(attend(qkv, kind))
        return x + self.down(F.gelu(self.up(self.norm2(x)), approximate='tanh'))


@lru_cache(maxsize=8)
def sinusoid(width, device):
    t = torch.arange(32768, device=device, dtype=torch.float32)
    f = torch.arange(0, width, 2, device=device, dtype=torch.float32)
    phase = t[:, None] * 10000**(-f/width)
    return .015 * torch.stack((phase.sin(), phase.cos()), -1).flatten(1)


def regroup(x, order):
    if order is None:
        return x
    return x.index_select(-1, order)


class Reader(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.kind = ('dense' if arm in ('Dense', 'Small') else
                     'local' if arm == 'Local' else 'tree')
        width = 192 if arm == 'Small' else 256
        groups = 1 if arm in ('Small', 'Dense', 'Tree') else 2
        self.width = width
        self.embed = nn.Embedding(256, width)
        nn.init.normal_(self.embed.weight, std=.03)
        self.layers = nn.ModuleList(Layer(width, groups) for _ in range(4))
        self.norm = nn.LayerNorm(width)
        order = None
        if arm in ('Cross', 'Local'):
            order = torch.arange(width).view(2, 2, HEAD).transpose(0, 1).reshape(-1)
        if arm == 'Random':
            order = torch.randperm(width, generator=torch.Generator().manual_seed(7143))
        self.register_buffer('order', order, persistent=False)
        self.register_buffer('inv', None if order is None else order.argsort(), persistent=False)

    def forward(self, tokens, *, last=False, erase=False):
        x = self.embed(tokens) + sinusoid(self.width, tokens.device)[:tokens.size(1)]
        kind = 'local' if erase and self.kind == 'tree' else self.kind
        for i, layer in enumerate(self.layers):
            if i:
                x = regroup(x, self.order if i%2 else self.inv)
            x = layer(x, kind)
        x = regroup(x, self.inv)
        return F.linear(self.norm(x[:, -1] if last else x), self.embed.weight)


def cost(arm, t):
    """Projection MACs and rectangular attention lanes per head, per sequence."""
    w = 192 if arm == 'Small' else 256
    p = w if arm in ('Dense', 'Tree', 'Small') else 128
    levels = (t//BLOCK-1).bit_length()
    dense = arm in ('Small', 'Dense')
    slots = t*(t+1)//2 if dense else t*(BLOCK+levels+(BLOCK+1)/2)
    return dict(projection_macs=4*12*w*p*t, output_macs=t*w*256,
                causal_slots=int(slots), attention_macs=int(4*2*w*slots),
                rectangle_per_head=t*t if dense else t*(2*BLOCK+levels))
