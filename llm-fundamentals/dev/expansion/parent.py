"""A standalone S4 packet and direct expansion into three ordered messages."""
import torch
from torch import nn
from torch.nn import functional as F

from subword_tree import transmit
from .base import binary, recover, splice

MASKS = dict(clean=-1, left=0, middle=1, right=2)


def residual(inputs, outputs):
    tail = nn.Linear(1024, outputs)
    nn.init.zeros_(tail.weight)
    nn.init.zeros_(tail.bias)
    return nn.Sequential(nn.Flatten(), nn.LayerNorm(inputs),
                         nn.Linear(inputs, 1024), nn.GELU(), tail)


def erase(children, missing):
    slot = torch.arange(3, device=children.device)
    drop = slot[None, :] == missing.reshape(-1, 1)
    return children.masked_fill(drop[:, :, None, None], 0.)


class Parent(nn.Module):
    """Only the two residuals learn. No activations are passed around the packet."""
    def __init__(self):
        super().__init__()
        self.writer = residual(1536, 1024)
        self.reader = residual(1024, 1536)

    def pack(self, codec, x, missing, level=1):
        clean = erase(x, missing)
        endpoints = torch.stack((clean[:, 0], clean[:, 2]), dim=1)
        update = self.writer(clean).view_as(endpoints)
        # Keep the scale of the frozen writer input. An erased edge starts
        # at zero rather than amplifying a tiny estimate to unit norm.
        prepared = endpoints + .02 * update.float()
        return binary(codec, prepared, level)

    def expand(self, codec, packet, level=1):
        assert packet.dtype == torch.float16 and packet.shape[1:] == (2, 256)
        ends = recover(codec, packet, level)
        base = torch.stack((ends[:, 0], splice(ends), ends[:, 1]), dim=1)
        return transmit(base + .02 * self.reader(ends).view_as(base).float())


def overlap(logits):
    """Two distributions over the same eight content positions."""
    return (logits[:, :-1, 4:].flatten(1, 2),
            logits[:, 1:, :4].flatten(1, 2))


def agreement(logits):
    """Jensen-Shannon divergence, in nats, on shared positions only."""
    a, b = overlap(logits.float())
    p = (a * .5).softmax(-1)
    q = (b * .5).softmax(-1)
    mid = (p + q) * .5

    def entropy(x):
        return -(x * x.clamp_min(1e-30).log()).sum(-1)

    return (entropy(mid) - (entropy(p) + entropy(q)) * .5).mean()


def losses(codec, network, x, missing, consistent):
    target = x.detach().float()
    packet = network.pack(codec, target, missing)
    restored = network.expand(codec, packet)
    reconstruction = 1 - F.cosine_similarity(restored, target, dim=-1).mean()
    if consistent:
        logits = codec.read(restored.flatten(0, 1)).view(len(x), 3, 8, -1)
        auxiliary = agreement(logits)
    else:
        auxiliary = reconstruction.new_zeros(())
    return torch.stack((reconstruction + .05 * auxiliary, reconstruction, auxiliary))
