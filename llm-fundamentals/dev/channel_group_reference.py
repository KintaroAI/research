"""F169. Audit 128-channel bundles with explicit products and full causal softmax."""
import math

import torch

import channel_reference as f165


OTHER = {'Cycle256': 'Layer256', 'Layer256': 'Cycle256'}


def _bits(arm, bundles):
    """Read the planned schedule without consulting any Stage's pairing bit."""
    cycle = tuple(range(bundles.bit_length()-1))
    assert 2**len(cycle) == bundles and arm in OTHER
    period = cycle if arm == 'Cycle256' else tuple(k for k in cycle for _ in range(4))
    return (period*16)[:16]


def _paths(model):
    """Compose measured source → destination links, excluding shared normalization."""
    n = model.width//128
    reach = torch.eye(n, dtype=torch.bool)
    labels = torch.arange(n)
    bits = _bits(model.arm, n)
    for index, bit in enumerate(bits):
        name = f165.MAPS[index%4]
        stages = getattr(model.layers[index//4], name).stages
        assert len(stages) == 1
        stage = stages[0]
        fan_in = 1024 if name == 'down' else 256
        fan_out = {'qkv': 768, 'out': 256, 'up': 1024, 'down': 256}[name]
        assert stage.weight.shape == (n//2, fan_in, fan_out)

        # One row per source bundle. Distinct offsets also reveal head swaps.
        offsets = torch.linspace(.125, 1., fan_in//2, dtype=torch.double)
        basis = torch.eye(n, dtype=torch.double)[:, :, None]
        x = (basis*offsets).reshape(1, n, -1)
        y = stage(x)
        expected = f165._product(x, stage.weight, bit, n)
        torch.testing.assert_close(y, expected, rtol=1e-10, atol=1e-10)
        links = y.reshape(n, n, -1).ne(0).any(-1)
        wanted = (labels[:, None] == labels) | (labels[:, None] == (labels ^ (1 << bit)))
        assert torch.equal(links, wanted)
        reach = (reach[:, :, None] & links[None]).any(1)
        # Both schedules eventually reach everything, but at different rates.
        changes = index+1 if model.arm == 'Cycle256' else index//4+1
        assert torch.all(reach.sum(0) == min(2**changes, n))
    return int(reach.sum(0).min())


def logits(model, tokens, *, arm=None, embedded=None):
    """Independent differentiable FP64 forward. Optionally change only the wiring."""
    n = model.width//128
    bits = iter(_bits(model.arm if arm is None else arm, n))
    t = torch.arange(tokens.size(1), dtype=torch.float32)
    phase = t[:, None] * 10000**(-torch.arange(0, model.width, 2, dtype=torch.float32)/model.width)
    position = .015 * torch.stack([phase.sin(), phase.cos()], dim=-1).flatten(1)
    x = (model.embed.weight[tokens] if embedded is None else embedded) + position

    def project(value, module):
        return f165._product(value, module.stages[0].weight, next(bits), n)

    for layer in model.layers:
        # The two heads in each 128-channel bundle normalize and attend separately.
        z = project(f165._norm(x, layer.norm1), layer.qkv)
        x = x + project(f165._attention(z, normalized=True), layer.out)
        u = project(f165._norm(x, layer.norm2), layer.up)
        h = .5*u*(1 + torch.tanh(math.sqrt(2/math.pi)*(u + .044715*u**3)))
        x = x + project(h, layer.down)
    return f165._norm(x, model.norm) @ model.embed.weight.T


@torch.no_grad()
def check(model, x):
    """Run on a CPU FP32 model. Restore the original precision even on failure."""
    assert x.device.type == 'cpu' and x.dtype == torch.long and x.ndim == 2
    assert len(model.layers) == 4 and model.width in (512, 1024, 2048)
    assert all(p.device.type == 'cpu' and p.dtype == torch.float32 for p in model.parameters())
    # Four layers of 12 projection widths, nine affine norms, shared byte table.
    params = model.width*(4*12*256 + 9*2 + 256)
    assert sum(p.numel() for p in model.parameters()) == params
    try:
        model.double()
        reach = _paths(model)
        expected = logits(model, x)
        alternate = logits(model, x, arm=OTHER[model.arm])
        return dict(error=float((model(x)-expected).abs().max()),
                    wrong=float((alternate-expected).abs().max()), params=params, reach=reach)
    finally:
        model.float()
