"""F232. Append one byte at a time, keeping only the live Recent pages.

An entry in Pages.live maps exclusive end block to (physical page, width).
Slots need not move when an exact page becomes remote. A merge consumes a
sibling pair, stores the parent in the first slot and frees the second.
"""
import math

import torch
from torch.nn import functional as F

from crossed import BLOCK as B, sinusoid


class Pages:
    """Generate Recent by delaying binary carries, with no tree archive."""
    def __init__(self, prior):
        self.prior = prior  # None means full Dense history
        self.live = {}
        self.end, self.level = 2, 1
        self.block = 0

    def append(self):
        """Reserve the current page. Return its slot and any merge to do first."""
        n = 0 if self.prior is None else max(0, self.block-self.prior)
        action = None
        if n & (n-1):  # n-bit_length(n) increases exactly on nonpowers
            # Next carry in increasing order of (exclusive end, span).
            width = 1 << self.level
            assert self.end <= n and self.end % width == 0
            left, u = self.live.pop(self.end-width//2)
            slot, v = self.live.pop(self.end)
            assert u == v == width//2
            self.live[self.end] = (left, width)
            action = left, width
            if self.end % (width*2) == 0:
                self.level += 1
            else:
                self.end += 2
                self.level = 1
        else:
            slot = len(self.live)
        self.block += 1
        self.live[self.block] = (slot, 1)
        return slot, action


def occupied(block, prior):
    """Physical pages including this zero-based block's unfilled tail."""
    n = 0 if prior is None else max(0, block-prior)
    return block+1-n+n.bit_length()


class Store:
    def __init__(self, prior, blocks, like):
        self.prior = prior
        capacity = occupied(blocks-1, prior)
        self.kv = like.new_zeros(capacity, B, 4, 2, 64)
        self.bias = like.new_full((capacity, B), -torch.inf)
        self.index = torch.zeros(1, dtype=torch.long, device=like.device)
        self.reset()

    def reset(self):
        self.pages = Pages(self.prior)
        self.log = []
        self.index.zero_()
        self.bias.fill_(-torch.inf)
        self.kv.zero_()

    def begin(self, weighted):
        slot, merge = self.pages.append()
        if merge:
            left, width = merge
            # Each child yields one half of the parent. Finish reading
            # the left child before overwriting any part of its storage.
            for half, page in enumerate((left, slot)):
                pairs = self.kv[page].unflatten(0, (B//2, 2)).mean(1)
                self.kv[left,half*B//2:(half+1)*B//2].copy_(pairs)
            self.bias[left].fill_(math.log(width) if weighted else 0.)
        self.bias[slot].fill_(-torch.inf)
        self.index.fill_(slot*B)
        self.log.append([len(self.pages.live), int(merge is not None)])
        return len(self.pages.live)

    def attend(self, z, pages):
        # Current page has an arbitrary address. One write makes only
        # this byte visible. SDPA's upper-left causal mask would be wrong.
        kv = self.kv[:pages].flatten(0, 1)
        mask = self.bias[:pages].flatten()
        kv.index_copy_(0, self.index, z[:, :, 1:])
        mask.index_fill_(0, self.index, 0.)
        self.index.add_(1)
        k, v = kv.transpose(0, 1).unsqueeze(0).unbind(-2)
        q = z[:, :, :1]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[None])
        return y.reshape(1, 256)


class Stream:
    """Static single-query kernel for each occupied shape, dynamic page addresses."""
    def __init__(self, model, arm, length):
        if arm not in ('Dense', 'Recent') or length % B or not B <= length <= 32768:
            raise ValueError((arm, length))
        assert model.arm == 'Dense' and len(model.layers) == 4
        assert all(len(layer.qkv._forward_hooks) == 1 for layer in model.layers)
        self.model = model
        self.blocks = length//B
        like = model.embed.weight
        self.inputs = torch.zeros(length, device=like.device, dtype=torch.long)
        self.pos = sinusoid(256, like.device)
        self.t = self.inputs.new_zeros(1)
        self.last = like.new_zeros(256)
        priors = (1, 1, 1, 4) if arm == 'Recent' else (None,)*4
        self.layers = [Store(w, self.blocks, like) for w in priors]
        self.graphs = {}

    def reset(self, tokens):
        assert tokens.shape == self.inputs.shape
        self.inputs.copy_(tokens)
        self.t.zero_()
        for cache in self.layers:
            cache.reset()

    def step(self, sizes):
        m = self.model
        x = m.embed(self.inputs.index_select(0, self.t)) + self.pos.index_select(0, self.t)
        for layer, cache, count in zip(m.layers, self.layers, sizes, strict=True):
            z = layer.qkv(layer.norm1(x)).reshape(1, 4, 3, 64)
            x = x + layer.out(cache.attend(z, count))
            x = x + layer.down(F.gelu(layer.up(layer.norm2(x)), approximate='tanh'))
        self.last.copy_(F.linear(m.norm(x), m.embed.weight).view(-1))
        self.t.add_(1)

    def capture(self):
        """Capture with disposable inputs and reset all state before real reads."""
        assert self.inputs.is_cuda and not self.graphs
        side = torch.cuda.Stream()
        # All graphs execute serially in capture order. No temporary survives
        # a replay. Only the caller-owned buffers carry data across steps.
        self.pool = torch.cuda.graph_pool_handle()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for j in range(self.blocks):
                key = tuple(occupied(j, c.prior) for c in self.layers)
                if key in self.graphs:
                    continue
                self.t.zero_()
                for c in self.layers:
                    c.index.zero_()
                for _ in range(3):
                    self.step(key)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=side, pool=self.pool):
                    self.step(key)
                self.graphs[key] = graph
        torch.cuda.current_stream().wait_stream(side)

    def stream(self, *, save=False, weighted=True, events=None):
        # Inputs, positions and weights are resident. No synchronization
        # or host-side data-dependent choices in the loop.
        if save:
            result = self.last.new_empty(len(self.inputs), 256)
        if events:
            events[0].record()
        for j in range(self.blocks):
            key = tuple(c.begin(weighted) for c in self.layers)
            graph = self.graphs[key] if self.graphs else None
            for k in range(B):
                if graph is None:
                    self.step(key)
                else:
                    graph.replay()
                if save:
                    result[j*B+k].copy_(self.last)
            if events:
                events[j+1].record()
        return result if save else self.last

    def counters(self):
        """Derive slots from the physical sizes actually passed to SDPA."""
        rows = [c.log for c in self.layers]
        padded = B*B*sum(n for layer in rows for n, _ in layer)
        legal = padded - len(rows)*self.blocks*(B*(B-1)//2)
        return dict(kv=sum(c.kv.nbytes for c in self.layers),
                    bias=sum(c.bias.nbytes for c in self.layers),
                    pages=[len(c.kv) for c in self.layers], events=rows,
                    merges=[sum(m for _, m in layer) for layer in rows],
                    legal=legal, padded=padded, graphs=len(self.graphs))
