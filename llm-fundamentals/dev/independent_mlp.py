"""F00042. A packed bank of independent next-character models with local Adam clocks."""

import torch
from torch import nn
from torch.nn import functional as F


CONTEXT = 8
VOCAB = 27
HIDDEN = 16
INPUTS = CONTEXT * VOCAB
PARAMS = HIDDEN * (INPUTS + 1) + VOCAB * (HIDDEN + 1)
LR, BETA1, BETA2, EPS = .003, .9, .99, 1e-8


def _initial(seed):
    # Default Linear initialization. The private CPU seed leaves the stream RNG alone.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        args = dict(device='cpu', dtype=torch.float32)
        first = nn.Linear(INPUTS, HIDDEN, **args)
        last = nn.Linear(HIDDEN, VOCAB, **args)
        return torch.cat([p.detach().flatten() for layer in (first, last) for p in layer.parameters()])


def _forward(rows, x):
    """Each row holds W1, b1, W2, b2 in PyTorch Linear order."""
    w1, b1, w2, b2 = rows.split((HIDDEN * INPUTS, HIDDEN, VOCAB * HIDDEN, VOCAB), dim=1)
    # Multiplying by eight concatenated one-hot vectors picks one weight per
    # position and hidden unit. No character value has a shared embedding.
    i = x[:, None, :, None].expand(-1, HIDDEN, -1, 1)
    chosen = w1.view(-1, HIDDEN, CONTEXT, VOCAB).gather(3, i)
    hidden = F.gelu(chosen.squeeze(3).sum(2) + b1)
    return torch.bmm(w2.view(-1, VOCAB, HIDDEN), hidden.unsqueeze(2)).squeeze(2) + b2


class Bank:
    """One private 216→16→27 GELU predictor and optimizer per row."""

    def __init__(self, n, seed=2742, device='cuda'):
        if n < 1:
            raise ValueError('Expected at least one model')
        self.weights = _initial(seed).to(device).repeat(n, 1)
        self.m = torch.zeros_like(self.weights)
        self.v = torch.zeros_like(self.weights)
        self.steps = torch.zeros(n, device=device, dtype=torch.long)

    @torch.no_grad()
    def logits(self, x, ids):
        return _forward(self.weights.index_select(0, ids), x)

    @torch.enable_grad()
    def step(self, x, y, ids):
        """Return pre-update nats. Only represented rows advance, exactly once."""
        active, inverse, counts = torch.unique(ids, sorted=True, return_inverse=True,
                                                return_counts=True)
        rows = self.weights.index_select(0, active).requires_grad_(True)
        cost = F.cross_entropy(_forward(rows.index_select(0, inverse), x), y, reduction='none')
        # Each model averages its own examples, including any repetitions.
        scale = counts.index_select(0, inverse).to(cost.dtype).reciprocal()
        grad, = torch.autograd.grad(cost, rows, grad_outputs=scale)
        self._adam(active, rows.detach(), grad)
        return cost.detach()

    @torch.no_grad()
    def _adam(self, active, rows, grad):
        t = self.steps.index_select(0, active).add_(1)
        m = self.m.index_select(0, active).lerp_(grad, 1 - BETA1)
        v = self.v.index_select(0, active).mul_(BETA2).addcmul_(grad, grad, value=1 - BETA2)
        # Match Adam's scalar bias correction even for rare, late first updates.
        age = t.double().unsqueeze(1)
        size = (LR / (1 - BETA1 ** age)).float()
        correction = (1 - BETA2 ** age).sqrt().float()
        denom = v.sqrt().div_(correction).add_(EPS)
        rows.addcdiv_(m * size, denom, value=-1.)
        self.weights.index_copy_(0, active, rows)
        self.m.index_copy_(0, active, m)
        self.v.index_copy_(0, active, v)
        self.steps.index_copy_(0, active, t)
