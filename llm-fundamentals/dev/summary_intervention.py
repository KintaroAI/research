"""F160. Swap only the older K/V summaries of a frozen Cross reader."""
import math
from unittest.mock import patch

import torch
from torch.nn import functional as F

import crossed
import normalized_stories as training
from story_normalized import _plain_attention

REMOTE = crossed.remote
CONDITIONS = ('intact', 'erased', 'donor')


def capture(model, x):
    """Read one independent intact stream. No recipient state enters this call."""
    saved = []
    def store(kv, enabled):
        assert enabled
        pooled = REMOTE(kv, enabled)
        saved.append(pooled)
        return pooled

    with patch.object(crossed, 'remote', store):
        logits = model(x)
    assert len(saved) == 4
    return logits, saved


def replace(model, x, bank):
    """Keep the recipient's local attention. Substitute the same slots in each layer."""
    layer = 0
    def use(kv, enabled):
        nonlocal layer
        assert enabled
        b, blocks, size, heads, pair, d = kv.shape
        item = bank[layer]
        assert item.shape == (b, blocks, (blocks-1).bit_length(), heads, pair, d)
        assert size == 128 and item.dtype == kv.dtype and item.device == kv.device
        layer += 1
        return item

    with patch.object(crossed, 'remote', use):
        logits = model(x)
    assert layer == len(bank) == 4
    return logits


def take(bank, rows):
    return [z.index_select(0, rows) for z in bank]


def scores(logits, target):
    nats = F.cross_entropy(logits.float().flatten(0, 1), target.flatten(), reduction='none')
    return nats.view_as(target), logits.argmax(-1) == target


def reduce_blocks(values):
    z = values.reshape(-1, 128)
    return torch.stack([z[:, :16].sum(1), z[:, 16:].sum(1)], -1)


def measure(model, x, y, bank):
    """Record sufficient statistics for each consecutive 128-target block."""
    outputs = (model(x), model(x, erase=True), replace(model, x, bank))
    losses, hits, errors = [], [], []
    for pred in outputs:
        nats, correct = scores(pred, y)
        losses.append(reduce_blocks(nats.double()))
        hits.append(reduce_blocks(correct))
        errors.append(torch.count_nonzero(pred[:, :256] != outputs[0][:, :256]))
    return torch.stack(losses), torch.stack(hits), torch.stack(errors).sum()


def validation(model, x, y, batch):
    """Build the bank first, from validation only, in native batch order."""
    saved, losses = [], []
    for inputs, target in zip(x.split(batch), y.split(batch), strict=True):
        logits, layers = capture(model, inputs)
        saved.append(layers)
        losses.append(scores(logits, target)[0].double())
    bank = [torch.cat(parts) for parts in zip(*saved, strict=True)]
    assert all(torch.isfinite(z).all() and not torch.count_nonzero(z[:, :2]) for z in bank)
    return bank, float(torch.cat(losses).mean())/math.log(2)


def controls(model, x, y, donor, bank):
    """Use the same bank gather and forward paths as in the main comparison."""
    intact = model(x)
    baseline, own = capture(model, x)
    erased = model(x, erase=True)
    paired = replace(model, x, bank)
    zero = replace(model, x, [torch.zeros_like(t) for t in bank])
    copied = replace(model, x, own)
    assert torch.equal(intact, baseline)
    assert all(torch.isfinite(z).all() for z in (intact, erased, paired))
    # Check that the cached, gathered rows are the intended donors at every layer.
    _, direct = capture(model, donor)
    assert all(torch.equal(a, b) for a, b in zip(bank, direct, strict=True))
    assert all(not torch.equal(a, b) for a, b in zip(bank, own, strict=True))
    split = x.shape[1]//2
    later = donor.clone()
    later[:, split:] = 255-later[:, split:]
    via_future = replace(model, x, capture(model, later)[1])
    later = x.clone()
    later[:, split:] = 255-later[:, split:]
    via_target = replace(model, later, bank)
    first = donor.clone()
    first[:, :128] = 255-first[:, :128]
    moved = replace(model, x, capture(model, first)[1])
    assert torch.equal(paired[:, :256], moved[:, :256])
    early = torch.equal(intact[:, :256], paired[:, :256]) and torch.equal(intact[:, :256], erased[:, :256])
    donor_prefix = torch.equal(paired[:, :split+256], via_future[:, :split+256])
    recipient_prefix = torch.equal(paired[:, :split], via_target[:, :split])

    oracle = torch.zeros(*y.shape, 256, device=y.device).scatter_(-1, y.unsqueeze(-1), 30.)
    hit, good = scores(oracle, y)
    miss, bad = scores(oracle.roll(1, -1), y)
    errors = (~good | (hit >= 1.e-5*math.log(2))).sum() + (bad | (miss <= 20*math.log(2))).sum()
    partition = 0
    for pred in (intact, erased, paired):
        z = pred.double()
        expected = z.logsumexp(-1) - z.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        actual = scores(pred, y)[0].double()
        partition += int((~torch.isclose(actual, expected, atol=2.e-6, rtol=2.e-6)).sum())
    changed = int((moved[:, 256:] != paired[:, 256:]).sum())
    return dict(self_copy=torch.equal(intact, copied), zero_copy=torch.equal(erased, zero),
                early=early, donor_prefix=donor_prefix, recipient_prefix=recipient_prefix,
                changed=changed, readout_errors=int(errors), partition_errors=partition)


def explicit_attention(local, donor):
    """Independent FP64 attention. Direct older means, no prefix table or remote()."""
    t = len(local)
    q, k, v = local.reshape(t, 4, 3, 64).transpose(0, 1).unbind(2)
    older = donor.reshape(t, 4, 3, 64).transpose(0, 1)[:, :, 1:].flatten(2)
    recent = torch.cat((k, v), -1)
    mask = torch.ones(128, 128, dtype=torch.bool).triu(1)
    outputs = []
    for i in range(0, t, 128):
        slots = []
        # Skip the immediately preceding block. Each earlier band doubles in width.
        stop = max(0, i-128)
        width = 128
        while width < t:
            start = max(0, stop-width)
            slots.append(older[:, start:stop].mean(1, keepdim=True) if start < stop
                         else older.new_zeros(4, 1, 128))
            stop = start
            width *= 2
        if not i:
            slots.append(older.new_zeros(4, 128, 128))
        slots.append(recent[:, max(0, i-128):i+128])
        keys, values = torch.cat(slots, dim=1).chunk(2, -1)
        weights = (q[:, i:i+128] @ keys.transpose(1, 2))/8
        weights[:, :, -128:].masked_fill_(mask, -math.inf)
        outputs.append((weights.softmax(-1) @ values).transpose(0, 1).reshape(128, 256))
    return torch.cat(outputs)


@torch.no_grad()
def reference(model, x, donor):
    """F143 explicit block matrices, F151 independent RMS and direct paired masks."""
    audit = training.audit.f143
    model.double()
    state = model.state_dict()
    projected = []

    def save(z, arm):
        scaled = training.high.independent(z)
        projected.append(scaled)
        return _plain_attention(scaled, arm)

    def substitute(z, arm):
        assert arm == 'Cross'
        return explicit_attention(training.high.independent(z), projected.pop(0))

    with patch.object(audit, 'attention', save):
        donor_ref = audit.reference(donor, state, 'Cross')
    assert len(projected) == 4
    with patch.object(audit, 'attention', substitute):
        expected = audit.reference(x, state, 'Cross')
    assert not projected
    direct, slots = capture(model, donor[None])
    swapped = replace(model, x[None], slots)
    delta = torch.maximum((direct[0]-donor_ref).abs().max(), (swapped[0]-expected).abs().max())
    model.float()
    return float(delta)
