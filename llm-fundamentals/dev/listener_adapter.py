"""F418. Only a pair of FP16 vectors crosses from writer to listener."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

from subword_common import Step, fingerprint, vector
from subword_model import WIDTH, WORDS
from subword_tree import Tree

TREES = ('Copy', 'Shift', 'Sibling', 'Split')
FITS = TREES + ('Pool', 'Last', 'Blank')
READERS = ('Full', 'Tail') + FITS
BATCH = 256


def state(model):
    return fingerprint(vector(model).cpu().numpy())


def writer(path, device):
    weights = torch.load(path, map_location='cpu', weights_only=True)
    m = Tree('Mean')
    m.load_state_dict({k[5:]: v for k, v in weights.items() if k.startswith('tree.')})
    return m.to(device).eval().requires_grad_(False)


class Bridge(nn.Module):
    """Use the language model's nominal embedding scale in both positions."""
    def __init__(self, rms):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 512),
                                 nn.GELU(), nn.Linear(512, 512))
        self.length = rms * math.sqrt(WIDTH)

    def forward(self, messages):
        x = self.net(messages.flatten(1).float())
        return F.normalize(x.float().view(-1, 2, WIDTH), dim=-1)*self.length


def fresh(lm):
    torch.manual_seed(4181)
    table = lm.table.weight[:WORDS]
    return Bridge(table.square().mean().sqrt().item()).to(table.device)


def simple(name, lm, ids):
    if name == 'Pool':
        x = lm.table(ids)
        return torch.stack([x[:, :-1].mean(1), x[:, -1]], dim=1)
    if name == 'Blank':
        return lm.table.weight[:2].expand(len(ids), -1, -1)
    assert name == 'Last'
    return lm.table(ids[:, -2:])


@torch.no_grad()
def messages(name, lm, tree, source):
    """Always encode a whole message independently. No later IDs are inputs."""
    assert source.ndim == 2 and source.shape[1] == 16
    assert len(source) % BATCH == 0 and source.dtype == torch.long
    assert (name in TREES) == (tree is not None)
    if tree is None:
        return torch.cat([simple(name, lm, x).half() for x in source.split(1024)])
    rows = torch.empty((len(source), 2, WIDTH), device=source.device, dtype=torch.float16)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
        for x, dst in zip(source.split(BATCH), rows.split(BATCH), strict=True):
            # One level above the two consecutive 8-ID leaves.
            dst.copy_(tree.merge(tree.encode(x.reshape(-1, 8)), 1))
    assert torch.isfinite(rows).all()
    return rows


def predict(lm, prefix, next_ids, ends_only=False):
    """The output at the LAST prefix position predicts next_ids[:, 0]."""
    states = torch.cat([prefix, lm.table(next_ids[:, :-1])], 1)
    x = lm.hidden(states)[:, prefix.shape[1]-1:]
    if ends_only:
        assert next_ids.size(1) == 24
        x = torch.cat([x[:, :8], x[:, 16:]], 1)
    return lm.read(x)


def updater(model, lm, bank, targets, sample):
    def loss(adapter, indices):
        v = adapter(bank.index_select(0, indices))
        y = targets.index_select(0, indices)
        logits = predict(lm, v, y)
        return (F.cross_entropy(logits.float().flatten(0, 1), y.flatten()),)
    return Step(model, sample, loss)


@torch.no_grad()
def score(lm, prefix, next_ids):
    """Save selected logits and normalization separately for the CPU check."""
    assert next_ids.size(1) in (8, 24)
    result = []
    later = next_ids.size(1) == 24
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
        for x, y in zip(prefix.split(128), next_ids.split(128), strict=True):
            z = predict(lm, x, y, later)
            if not result:
                sample = z[:2].float().cpu().numpy()
            ids = torch.cat((y[:, :8], y[:, 16:]), 1) if later else y
            modal = z.argmax(-1)
            chosen = z.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
            normal = z.double().logsumexp(-1)
            result.append(torch.stack([chosen.double(), normal, modal.double()], -1))
    selected, total, mode = torch.cat(result).cpu().numpy().transpose(2, 0, 1)
    assert np.isfinite(total).all() and (total >= selected).all()
    return dict(chosen=selected.astype('f4'), total=total,
                pred=mode.astype('<u2'), sample=sample)
