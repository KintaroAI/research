"""F151 per-head attention scaling and checks against an explicit reference."""
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import check_story_depth as audit
from crossed import Reader, remote

NAMES = ('Dense', 'Cross', 'DenseRMS', 'CrossRMS')


def normalize(projected):
    """Keep QKV packed by head. Normalize before forming any remote means."""
    packed = projected.unflatten(-1, (4, 3, 64))
    qk = packed[..., :2, :]
    if qk.dtype != torch.float64:  # FP64 is reserved for the CPU checks.
        qk = qk.float()
    qk = qk * torch.rsqrt(qk.square().mean(-1, keepdim=True) + 1.e-6)
    return torch.cat((qk.to(projected.dtype), packed[..., 2:, :]), -2).reshape_as(projected)


def scaled(module, inputs, output):
    return normalize(output)


def configure(model, name):
    assert name in NAMES and model.arm == name.removesuffix('RMS')
    if name.endswith('RMS'):
        for layer in model.layers:
            layer.qkv.register_forward_hook(scaled)
    return model


def initial(name):
    torch.manual_seed(1461)
    return Reader(name.removesuffix('RMS'))


def independent(z):
    """Evaluate in double via vector lengths with epsilon inside the radical."""
    q, k, v = z.double().unflatten(-1, (4, 3, 64)).unbind(-2)
    def unit(x):
        return 8*x / torch.sqrt(torch.linalg.vector_norm(x, dim=-1, keepdim=True)**2 + 64e-6)
    return torch.stack([unit(q), unit(k), v], -2).view_as(z)


def explicit(model, tokens, name):
    # F143 uses block-diagonal matrices, explicit key ranges, masks and softmax.
    original = audit.f143.attention
    def attention(z, arm):
        return original(independent(z) if name.endswith('RMS') else z, arm)
    with patch.object(audit.f143, 'attention', attention):
        return audit.f143.reference(tokens, dict(model.named_parameters()), model.arm)


def cpu_check(name, row):
    model = initial(name).double()
    x, target = row[:-1], row[1:]
    with torch.no_grad():
        plain = model(x[None])[0]
    configure(model, name)
    actual = model(x[None])[0]
    ref = explicit(model, x, name)
    assert actual.shape == ref.shape == (2048, 256)
    params = [layer.qkv.weight for layer in model.layers]
    def grads(z):
        return torch.autograd.grad(F.cross_entropy(z, target), params)
    errors, lengths = [], []
    for a, b in zip(grads(actual), grads(ref), strict=True):
        # Packed head groups have 1 or 2 input groups, with QKV within each head.
        for ga, gb in zip(a.reshape(-1, 3, 64).unbind(1), b.reshape(-1, 3, 64).unbind(1)):
            assert ga.norm() > 0 and gb.norm() > 0
            errors.append(float((ga-gb).norm()/gb.norm()))
            lengths.append(float(gb.norm()))
    return dict(logits=float((actual.detach()-ref.detach()).abs().max()), grad=errors,
                reference_norms=lengths, changed=float((actual.detach()-plain).abs().max()))


def bound(z, pooled):
    b, t, _ = z.shape
    packed = z.view(b, t, 4, 3, 64)
    q, k, _ = packed.unbind(3)
    kmax = k.float().norm(dim=-1).max()
    if pooled:
        kv = packed.view(b, t//128, 128, 4, 3, 64)[..., 1:, :]
        means = remote(kv, True)
        kmax = torch.maximum(kmax, means[..., 0, :].float().norm(dim=-1).max())
    return float(q.float().norm(dim=-1).max()*kmax/8)


@torch.no_grad()
def check_vectors(name, x):
    # Hooks on both sides of the intervention record the actual training dtype.
    assert name.endswith('RMS')
    model = initial(name).cuda()
    raw, used = [], []
    for layer in model.layers:
        layer.qkv.register_forward_hook(lambda m, a, z: raw.append(z))
    configure(model, name)
    for layer in model.layers:
        layer.qkv.register_forward_hook(lambda m, a, z: used.append(z))
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
        model(x)
    assert len(raw) == len(used) == 4
    results = []
    for z, after in zip(raw, used, strict=True):
        assert z.dtype == after.dtype == torch.bfloat16
        expected = independent(z).to(z.dtype)
        q, k, v = (after.float()-expected.float()).view(-1, 3, 64).unbind(1)
        bad = z.view(-1, 3, 64).clone()
        bad[:, :2].mul_(100)
        # The self score is a legal candidate at every position.
        damaged = (bad[:, 0].float()*bad[:, 1].float()).sum(-1)/8
        pool = model.kind == 'tree'
        results.append(dict(qk=max(float(q.abs().max()), float(k.abs().max())),
                            v=int(torch.count_nonzero(v)), raw=float(damaged.abs().max()),
                            direct=bound(after, pool), repaired=bound(normalize(bad.view_as(z)), pool)))
    return results
