"""Dyadic attention index with prefix-safe bounded beam search.

Input shapes are [heads, time, width] or [heads, queries, width].
A route contains winners at the finest scale, disjoint rejected nodes
and per-query visit counts. No ranking tensor spans the full past.
"""
import math
from typing import NamedTuple

import torch


class Level(NamedTuple):
    size: int
    k: torch.Tensor
    v: torch.Tensor
    low: torch.Tensor | None
    high: torch.Tensor | None


class Route(NamedTuple):
    winners: torch.Tensor
    rejected: list
    visits: torch.Tensor


def build(k, v, leaf=32, bounds=False):
    """Cache each complete node once, in order from leaves to root."""
    if k.ndim != 3 or k.shape != v.shape or leaf <= 0 or k.size(1) < leaf:
        raise ValueError('expected complete KV leaves')
    levels = []
    low = high = k if bounds else None
    size, step = leaf, leaf
    while k.size(1) >= step:
        def groups(x):
            return x[:, :x.size(1)//step*step].unflatten(1, (-1, step))
        k, v = groups(k).mean(2), groups(v).mean(2)
        if bounds:
            low, high = groups(low).amin(2), groups(high).amax(2)
        levels.append(Level(size, k, v, low, high))
        size, step = 2*size, 2
    return levels


def take(x, ids):
    """Gather within each head. Callers mask all -1 padding."""
    head = torch.arange(x.size(0), device=x.device).view(-1, 1, 1)
    return x[head, ids.clamp_min(0)]


def rank(q, level, ids, method):
    if method == 'First':
        return -ids.to(torch.float64)
    if method == 'Recent':
        return ids.to(torch.float64)
    if method == 'Bound':
        if level.low is None:
            raise ValueError('build with bounds=True for Bound')
        return torch.maximum(q.unsqueeze(2)*take(level.low, ids),
                             q.unsqueeze(2)*take(level.high, ids)).sum(-1)
    if method in ('Mean', 'Rotated'):
        return (q.unsqueeze(2)*take(level.k, ids)).sum(-1)
    raise ValueError(method)


def choose(ids, score, beam):
    """Candidates arrive in increasing order. Duplicate invalid slots are fine."""
    order = score.masked_fill(ids < 0, -torch.inf).argsort(dim=-1, descending=True, stable=True)
    ranked = ids.gather(-1, order)
    return ranked[..., :beam], ranked[..., beam:]


def descend(q, levels, cut, method='Mean', beam=4):
    """Open at most 2*beam + 1 nodes per depth, independently per query.

    cut is the exclusive end of remote memory in tokens, aligned
    to the leaf size. An odd number of complete nodes implies one
    more left child along the incomplete boundary path. Add only
    that complete child. The pending parent is never scored.
    """
    if q.ndim != 3 or cut.shape != q.shape[1:2] or beam < 1:
        raise ValueError('query shape or beam')
    if method == 'Rotated':
        q = q.roll(17, dims=-1)
    visits = torch.zeros(q.shape[:2], dtype=torch.long, device=q.device)
    kept = visits.unsqueeze(-1)[..., :0]
    rejected = []
    for level in reversed(levels):
        count = cut // level.size
        boundary = torch.where(count % 2 == 1, count-1, -1)
        kids = torch.stack((2*kept, 2*kept+1), dim=-1).flatten(-2).clamp_min(-1)
        ids = torch.cat((kids, boundary[None, :, None].expand(q.size(0), -1, 1)), -1)
        ids = ids.sort(dim=-1).values
        visits = visits + (ids >= 0).sum(-1)
        kept, rest = choose(ids, rank(q, level, ids, method), beam)
        if rest.size(-1):
            rejected.append((level, rest))
    return Route(kept, rejected, visits)


def local_start(pos, block=128):
    return ((pos // block - 1)*block).clamp_min(0)


def gather_kv(pos, route, leaf, k, v, block=128):
    """Return local and reopened exact KV. Never index a future key."""
    local = local_start(pos, block)[:, None] + torch.arange(2*block, device=pos.device)
    local = local.masked_fill(local > pos[:, None], -1)
    old = (route.winners[..., None]*leaf + torch.arange(leaf, device=pos.device)).flatten(-2)
    ids = torch.cat((local.expand(k.size(0), -1, -1), old), -1)
    return take(k, ids), take(v, ids), ids


def read(q, k, v, pos, route, *, leaf=32, block=128, summaries=False):
    """Attention with optional multiplicity-weighted rejected siblings."""
    key, value, ids = gather_kv(pos, route, leaf, k, v, block)
    bias = torch.zeros_like(ids, dtype=q.dtype).masked_fill(ids < 0, -torch.inf)
    if summaries and route.rejected:
        keys, values, biases = [key], [value], [bias]
        for level, indices in route.rejected:
            keys.append(take(level.k, indices))
            values.append(take(level.v, indices))
            biases.append(torch.full_like(indices, math.log(level.size), dtype=q.dtype)
                          .masked_fill(indices < 0, -torch.inf))
        key, value, bias = map(lambda xs: torch.cat(xs, 2), (keys, values, biases))
    logits = (q.unsqueeze(2)*key).sum(-1) / math.sqrt(q.size(-1))
    prob = (logits+bias).softmax(-1)
    return (prob.unsqueeze(-1)*value).sum(-2)
