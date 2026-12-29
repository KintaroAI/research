"""F165 CPU audit. Reconstruct the wiring from the plan and the weights alone."""
import math

import torch


MAPS = ('qkv', 'out', 'up', 'down')


def _layout(model, layer, name):
    """Yield (pairing bit or None for Dense, input width, output width)."""
    d = model.width
    n = d // 64
    assert n >= 2 and 64*n == d and n & (n-1) == 0
    steps = n.bit_length()-1
    bits = {
        'Dense': [None],
        'Butterfly': range(steps),
        'Cycle': [(4*layer + MAPS.index(name)) % steps],
        'Fixed': [0],
    }[model.arm]
    for j, bit in enumerate(bits):
        incoming = 4*d if j == 0 and name == 'down' else d
        outgoing = d
        if j+1 == len(bits):
            outgoing *= {'qkv': 3, 'out': 1, 'up': 4, 'down': 1}[name]
        yield bit, incoming, outgoing


def _product(x, weight, bit, n):
    """Read and replace each pair by label, without a packed permutation."""
    if bit is None:
        return x @ weight[0]
    pieces = x.chunk(n, -1)
    result = [None]*n
    group = 0
    for low in range(n):
        high = low ^ (1 << bit)
        if low < high:
            joined = torch.cat((pieces[low], pieces[high]), -1)
            result[low], result[high] = (joined @ weight[group]).chunk(2, -1)
            group += 1
    assert group == len(weight)
    return torch.cat(result, -1)


def _paths(model):
    """Probe every source label at each stage and compose measured supports.

    The reach count ignores LayerNorm and the vocabulary. Residual paths add
    no destinations because each bundle also has a direct path to itself.
    """
    d = model.width
    n = d // 64
    labels = torch.arange(n)
    reach = torch.eye(n, dtype=torch.bool)
    for layer_index, layer in enumerate(model.layers):
        for name in MAPS:
            stages = getattr(layer, name).stages
            layout = _layout(model, layer_index, name)
            for stage, (bit, fan_in, fan_out) in zip(stages, layout, strict=True):
                groups = 1 if bit is None else n//2
                assert stage.weight.shape == (groups, fan_in//groups, fan_out//groups)
                # One independent source per row, all offsets distinguishable.
                basis = torch.eye(n, dtype=torch.double)[:, :, None]
                offsets = torch.linspace(.1, 1., fan_in//n, dtype=torch.double)
                probe = (basis*offsets).reshape(1, n, -1)
                actual = stage(probe)
                expected = _product(probe, stage.weight, bit, n)
                torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
                observed = actual.reshape(n, n, -1).ne(0).any(-1)
                wanted = torch.ones_like(observed) if bit is None else (
                    (labels[:, None] == labels) | (labels[:, None] == (labels ^ (1 << bit))))
                assert torch.equal(observed, wanted)
                reach = (reach[:, :, None] & observed[None]).any(dim=1)
    return int(reach.sum(0).min())


def _norm(x, layer):
    centered = x - x.mean(-1, keepdim=True)
    scale = (centered.square().mean(-1, keepdim=True) + 1e-5).sqrt()
    return centered / scale * layer.weight + layer.bias


def _attention(z, normalized):
    b, t = z.shape[:2]
    q, k, v = z.view(b, t, -1, 3, 64).transpose(1, 2).unbind(3)
    if normalized:
        def unit(a):
            return 8*a / (a.square().sum(-1, keepdim=True) + 64e-6).sqrt()
        q, k = unit(q), unit(k)
    scores = (q @ k.transpose(-1, -2)) / 8
    mask = torch.ones(t, t, dtype=torch.bool).triu(1)
    attention = scores.masked_fill(mask, -torch.inf).softmax(-1)
    return (attention @ v).transpose(1, 2).reshape(b, t, -1)


def logits(model, tokens, *, normalized=True, miswire=False, embedded=None):
    """Differentiable FP64 reference, preserving the original FP32 positions."""
    d = model.width
    t = torch.arange(tokens.size(1), dtype=torch.float32)
    phase = t[:, None] * 10000**(-torch.arange(0, d, 2, dtype=torch.float32)/d)
    position = .015 * torch.stack([phase.sin(), phase.cos()], dim=-1).flatten(1)
    x = (model.embed.weight[tokens] if embedded is None else embedded) + position
    for i, layer in enumerate(model.layers):
        def project(value, name):
            stages = getattr(layer, name).stages
            for stage, (bit, _, _) in zip(stages, _layout(model, i, name), strict=True):
                value = _product(value, stage.weight, bit, d//64)
            return value

        qkv = project(_norm(x, layer.norm1), 'qkv')
        mixed = project(_attention(qkv, normalized), 'out')
        if i == 0 and miswire:
            mixed = mixed.roll(64, dims=-1)
        x = x + mixed
        u = project(_norm(x, layer.norm2), 'up')
        h = .5*u*(1 + torch.tanh(math.sqrt(2/math.pi)*(u + .044715*u**3)))
        x = x + project(h, 'down')
    return _norm(x, model.norm) @ model.embed.weight.T


@torch.no_grad()
def check(model, x):
    """Run on a fresh CPU FP32 model. Leave its weights and RNG unchanged."""
    assert all(p.device.type == 'cpu' and p.dtype == torch.float32 for p in model.parameters())
    assert x.device.type == 'cpu' and x.dtype == torch.long and x.ndim == 2
    d = model.width
    extra = (d//64).bit_length()-2 if model.arm == 'Butterfly' else 0
    maps = 12*d*d if model.arm == 'Dense' else (12 + 4*extra)*128*d
    params = (256 + 2)*d + len(model.layers)*(maps + 4*d)
    assert sum(p.numel() for p in model.parameters()) == params
    try:
        model.double()
        reach = _paths(model)
        truth = logits(model, x)
        error = float((model(x)-truth).abs().max())
        plain = float((logits(model, x, normalized=False)-truth).abs().max())
        miswire = float((logits(model, x, miswire=True)-truth).abs().max())
        return dict(error=error, plain=plain, miswire=miswire, params=params, reach=reach)
    finally:
        model.float()
