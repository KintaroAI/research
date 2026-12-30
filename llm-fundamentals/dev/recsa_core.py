"""Recursive sparse attention for the F258 reader.

Chronological tree and pooler adapted from arXiv:2611.07232, sections
3 and A. Each F258 head owns one set of KV records (G=1). No n-by-n
scores on the inference path. This is a correctness reference for the
algorithm, not a memory-efficient CUDA kernel.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class Pooler(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.direction = nn.Parameter(F.normalize(torch.randn(width), dim=0))
        self.tau = nn.Parameter(torch.tensor(.05))
        self.gate = nn.Parameter(torch.tensor(1.))
        self.first = nn.Linear(2*width, width//2)
        self.last = nn.Linear(width//2, width, bias=False)
        nn.init.zeros_(self.first.bias)
        nn.init.zeros_(self.last.weight)

    def stage(self, number):
        for name, p in self.named_parameters():
            p.requires_grad_((name in ('direction', 'tau', 'gate')) == (number == 1))
            p.grad = None

    def forward(self, children):
        mean = children.mean(-2)
        dev = children - mean.unsqueeze(-2)
        sigma = dev.square().mean((-2, -1)).clamp_min(1e-12).sqrt().unsqueeze(-1)
        rho = mean.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        weights = (self.tau * (dev @ self.direction) / sigma).softmax(-1)
        diff = (weights.unsqueeze(-1) * dev).sum(-2)
        feature = torch.cat((mean/rho, diff/sigma), -1)
        shift = sigma * self.last(F.silu(self.first(feature)))
        penalty = (shift.mean(-2).square().sum(-1) /
                   mean.square().sum(-1).mean(-1).clamp_min(1e-12)).mean()
        return mean + self.gate * diff + shift, penalty


def group(x, c):
    # A partially filled right edge can only be on the mandatory path.
    # Its key and value can never be read out. Distillation uses full groups.
    pad = (-x.shape[-2]) % c
    if pad:
        x = F.pad(x, (0, 0, 0, pad))
    return x.unflatten(-2, (-1, c))


def build(key, value, pool, c, k):
    assert c >= 2 and k >= 1
    keys = [key.float().contiguous()]
    values = [] if value is None else [value.contiguous()]
    penalty = key.new_zeros((), dtype=torch.float32)
    while keys[-1].size(-2) > c*k:
        children = group(keys[-1], c)
        if pool is None:
            keys.append(children.mean(-2))
        else:
            with torch.autocast(key.device.type, enabled=False):
                parent, term = pool(children)
            keys.append(parent)
            penalty = penalty + term
        if values:
            values.append(group(values[-1], c).mean(-2))
    return keys, values, penalty


def gather(x, ix):
    """Read x[batch,head,candidate,:] only at the selected indices."""
    b, h, n, d = x.shape
    offset = torch.arange(b*h, device=ix.device).reshape(b, h, 1, 1) * n
    return x.flatten(0, 2).index_select(0, (ix+offset).flatten()).view(*ix.shape, d)


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a*cos - b*sin, a*sin + b*cos), -1)


def candidates(keys, q, times, rot, c, k, latest=False):
    """Yield each candidate's location, score, validity and inclusion in output.

    Valid entries always precede padding. Each level uses positions starting
    at zero in its own candidate list. Current nodes never compete. For a
    prefix that needs fewer levels, the extra levels all expand fully.
    """
    b, h, n, width = q.shape
    depth = len(keys)-1
    device = q.device
    ids = torch.arange(keys[-1].size(-2), device=device).expand(b, h, n, -1)
    valid = ids <= (times[:, None] // c**depth)
    for level in range(depth, -1, -1):
        # Relative RoPE on q gives the same logits as rotating q and k
        # separately, including at the boundary between selected subtrees.
        size = ids.size(-1)
        slot = torch.arange(size, device=device)
        distance = (valid.sum(-1, keepdim=True) - 1 - slot).clamp(min=0)
        qr = rotate(q.unsqueeze(-2), rot[0][distance], rot[1][distance])
        score = (qr * gather(keys[level], ids)).sum(-1) * width**-.5
        if not level:
            yield level, ids, score, valid, valid
            return
        rank = slot.float().expand_as(score) if latest else score.detach()
        current = ids == (times[:, None] // c**level)
        rank = rank.masked_fill(current, torch.inf).masked_fill(~valid, -torch.inf)
        pick = rank.topk(min(k, size), sorted=False).indices.sort(-1).values
        kept = valid.scatter(-1, pick, False)
        yield level, ids, score, valid, kept
        parents = ids.gather(-1, pick)
        ix = (parents.unsqueeze(-1)*c + torch.arange(c, device=device)).flatten(-2)
        valid = valid.gather(-1, pick).repeat_interleave(c, -1) & (
            ix <= (times[:, None] // c**(level-1)))
        ids = ix.clamp(max=keys[level-1].size(-2)-1)


def read(keys, values, q, times, rot, c, k, latest=False, trace=None):
    logits, indices = [], []
    for level, ids, s, valid, kept in candidates(keys, q, times, rot, c, k, latest):
        logits.append(s.masked_fill(~kept, -torch.inf))
        indices.append((level, ids))
        if trace is not None:
            trace.append((level, ids.detach(), valid.detach(), kept.detach()))
    weights = torch.cat(logits, -1).softmax(-1)
    result = 0.
    for (level, ids), a in zip(indices, weights.split([s.size(-1) for s in logits], -1)):
        result = result + (a.unsqueeze(-1) * gather(values[level], ids)).sum(-2)
    return result


def sparse(q, key, v, rot, pool=None, c=8, k=8, latest=False, traces=None, chunk=128):
    keys, values, _ = build(key, v, pool, c, k)
    times = torch.arange(q.size(-2), device=q.device)
    outputs = []
    for t in times.split(chunk):
        trace = [] if traces is not None else None
        outputs.append(read(keys, values, q.index_select(-2, t), t, rot, c, k, latest, trace))
        if traces is not None:
            traces.append(trace)
    return torch.cat(outputs, dim=-2).to(v.dtype)


def qkv(layer, x):
    b, n, d = x.shape
    q, key, v = layer.qkv(layer.in_norm(x)).view(b, n, 3, d//64, 64).transpose(1, 3).unbind(2)
    return (F.rms_norm(q.float(), (64,), eps=1e-6),
            F.rms_norm(key.float(), (64,), eps=1e-6), v)


def update(layer, x, h):
    x = x + layer.proj(h.transpose(1, 2).reshape_as(x))
    return x + layer.ff(layer.ff_norm(x))


def dense_attention(q, key, v, rot):
    cr, sr = rot[:, :q.size(-2)]
    return F.scaled_dot_product_attention(rotate(q, cr, sr).to(v.dtype),
                                          rotate(key, cr, sr).to(v.dtype), v, is_causal=True)


def predict(model, ids, pools=None, latest=False, c=8, k=8, select=None, observer=None,
            chunk=128, active=None):
    x = model.table(ids)
    for layer_id, layer in enumerate(model.layers):
        q, key, v = qkv(layer, x)
        if active is None or layer_id in active:
            pool = None if pools is None else pools[layer_id]
            traces = [] if observer is not None else None
            h = sparse(q, key, v, model.rot, pool, c, k, latest, traces, chunk)
            if observer is not None:
                observer(layer_id, traces)
        else:
            h = dense_attention(q, key, v, model.rot)
        x = update(layer, x, h)
    h = model.norm(x)
    return model.read(h if select is None else h[select])
