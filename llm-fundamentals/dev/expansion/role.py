"""F678. Fixed-position transfer panels and a factored probe of one saved leaf."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from event_memory import panel


def make(tok, split):
    """Cross direction (row ^ 1) and mention order (row ^ 2) with fixed filler.

    flip=0 makes the first member of the sorted pair the giver. Template
    parity gives the separate label for which role is mentioned first.
    """
    mid = panel.rows(split, 8, tok, seed=678)
    both = panel.rows(split, 16, tok, seed=678)
    first = both['pos'] == 0
    second = both['pos'] == 1
    left = both['x'][second, 4:8]
    right = both['x'][first, 8:12]
    x = np.concatenate([left, mid['x'], right], axis=1)
    assert np.array_equal(both['x'][first, :8], mid['x'])
    assert np.array_equal(both['x'][second, 8:], mid['x'])
    assert np.array_equal(panel.parse(x[:, 4:12], tok), mid['y'])
    group_size = 8 if split == 'train' else 16
    for half in (left, right):
        grouped = half.reshape(-1, group_size, 4)
        assert (grouped == grouped[:, :1]).all()
    y = mid['y']
    assert np.array_equal(y[::2, ::-1], y[1::2])
    assert np.array_equal(y, y[np.arange(len(y)) ^ 2])
    return dict(x=x, **{k: mid[k] for k in ('y', 'template', 'pair', 'family', 'flip')})


class Probe(nn.Module):
    """Only the message itself is available to the four heads at inference."""
    fields = (32, 32, 8, 2)

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(), nn.LayerNorm(512), nn.Linear(512, 512),
            nn.GELU(), nn.Linear(512, sum(self.fields)))

    def forward(self, messages):
        return self.net(messages)

    def loss(self, messages, labels, template):
        giver, item, recipient = labels.long().unbind(1)
        inverse = template.long() % 2
        first = torch.where(inverse.bool(), recipient, giver)
        second = torch.where(inverse.bool(), giver, recipient)
        heads = self(messages).split(self.fields, -1)
        return sum(F.cross_entropy(z, y) for z, y in zip(
            heads, (first, second, item, inverse), strict=True))

    @torch.no_grad()
    def predict(self, messages):
        first, second, item, inverse = [
            z.argmax(-1) for z in self(messages).split(self.fields, -1)]
        giver = torch.where(inverse.bool(), second, first)
        recipient = torch.where(inverse.bool(), first, second)
        return torch.stack((giver, item, recipient), dim=1)
