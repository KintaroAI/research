"""Task 00222. Two of twenty local feedforward experts alongside a shared half-width MLP."""
import math

import torch
from torch import nn
from torch.nn import functional as F


EXPERTS, WIDTH = 20, 192


def fixed_features(observed):
    """Use the four frames of each clip independently. History positions stay causal."""
    b = len(observed)
    if observed.shape[1:] != (24, 64, 64):
        raise ValueError("Expected six observed four-frame clips")
    down = F.avg_pool2d(observed.reshape(-1, 4, 64, 64).float(), 4)
    cells = down.reshape(b, 6, 4, 4, 4, 4, 4).permute(0, 1, 3, 5, 2, 4, 6)
    local = cells.reshape(b, 6, 16, 4, 16)
    x = local - local.mean((-1, -2), keepdim=True)
    return torch.cat((x, x.abs(), x.diff(dim=3).abs()), dim=3).flatten(3)


def layout(counts):
    prefix = F.pad(counts.cumsum(0), (1, 0))
    blocks = ((counts+31)//32).cumsum(0)
    return prefix, blocks


def reference(x, w, prefix):
    # Also works for a group with no rows. Slow fallback for CPU and parity tests.
    return torch.cat([F.linear(x[lo:hi], mat) for mat, lo, hi in zip(w, prefix[:-1], prefix[1:])])


class Experts(nn.Module):
    def __init__(self, original, arm):
        super().__init__()
        if arm not in ("Fixed", "Learned"):
            raise ValueError("Expected a routing method")
        self.arm, self.slow, self.ablate = arm, False, False
        self.common = nn.Sequential(nn.Linear(WIDTH, 384), nn.GELU(), nn.Linear(384, WIDTH))
        with torch.no_grad():
            self.common[0].weight.copy_(original[0].weight[:384])
            self.common[0].bias.copy_(original[0].bias[:384])
            self.common[2].weight.copy_(original[2].weight[:, :384])
            self.common[2].bias.copy_(original[2].bias)
        self.up = nn.Parameter(torch.empty(EXPERTS, WIDTH, WIDTH))
        self.bias = nn.Parameter(torch.empty(EXPERTS, WIDTH))
        self.down = nn.Parameter(torch.empty_like(self.up))
        for p, fan in ((self.up, WIDTH), (self.bias, WIDTH), (self.down, 768)):
            nn.init.uniform_(p, -1/math.sqrt(fan), 1/math.sqrt(fan))
        self.register_buffer("ids", torch.arange(EXPERTS), persistent=False)
        if arm == "Learned":
            self.gate = nn.Linear(WIDTH, EXPERTS)
        else:
            gen = torch.Generator().manual_seed(222)
            self.register_buffer("projection", torch.randn(176, 320, generator=gen))
            self.register_buffer("votes", torch.randn(320, EXPERTS, generator=gen))

    @torch.no_grad()
    def prepare(self, observed):
        if self.arm == "Fixed":
            features = fixed_features(observed)
            z = (features @ self.projection).unflatten(-1, (32, 10))
            bits = torch.zeros_like(z).scatter_(-1, z.argmax(-1, keepdim=True), 1.)
            scores = bits.flatten(-2) @ self.votes
            ids = scores.topk(2, dim=-1).indices
            # Two blank future grids have no observed pixels. Carry forward the
            # choices of the last known grid, including in autoregressive rollouts.
            self.fixed = torch.cat((ids, ids[:, -1:], ids[:, -1:]), dim=1).flatten(1, 2)

    def choose(self, x):
        if self.arm == "Learned":
            logits = self.gate(x)
            best, idx = logits.topk(2, dim=-1)
            gains = 2 * best.softmax(-1)
        else:
            idx = self.fixed
            gains = torch.ones_like(idx, dtype=x.dtype)
        counts = (idx.reshape(-1, 1) == self.ids).sum(0)
        self.choices = idx.detach()
        self.counts = counts.float()
        if self.arm == "Learned":
            mean = logits.softmax(-1).mean((0, 1))
            self.balance = EXPERTS * (mean * self.counts).sum() / idx.numel()
        else:
            self.balance = x.new_zeros(())
        return idx, gains, counts

    def forward(self, x):
        common = self.common(x)
        if self.ablate:
            return common
        idx, gains, counts = self.choose(x)
        prefix, blocks = layout(counts)
        ordered, order = torch.sort(idx.flatten(), stable=True)
        rows = x.reshape(-1, WIDTH).index_select(0, order//2)
        if x.is_cuda and not self.slow:
            from composite_gemm import Grouped
            def linear(a, w):
                return Grouped.apply(a, w, prefix, blocks)
        else:
            def linear(a, w):
                return reference(a, w, prefix)
        hidden = F.gelu(linear(rows, self.up) + self.bias.index_select(0, ordered))
        values = linear(hidden, self.down)
        restored = values.index_select(0, order.argsort()).reshape(*idx.shape, WIDTH)
        return common + (restored * gains[..., None]).sum(-2)
