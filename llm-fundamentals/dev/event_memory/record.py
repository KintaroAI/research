"""F674 frozen interface. One ordered 8-piece block yields one 12-byte record.

The audit separately receives relative word indices. Selection and ranking
never consult them. IDs must belong to F674's checked single-piece vocabulary.
"""
import json
from pathlib import Path

import numpy as np
import torch

from . import features, fusion, pointer
from .common import sha

CHECKPOINTS = {
    'local_context': 'c9b8d8bd6928687514d2f8b8f1ebf4b6d4ad4ff32e72f870f5f715bf6c98ca78',
    'e5_context': 'b4c933e74b1363cdec6b9f03d724b20e0e7d122ddb245f5a0dc3bb2535277230',
}
CALIBRATION = '3682c8631d671ab999ae9d2737cc116036422866615943955b76056ec7a5f9e1'


def locked(folder):
    folder = Path(folder)
    cfg = folder / 'confirmation.json'
    assert sha(cfg) == CALIBRATION
    for name, value in CHECKPOINTS.items():
        assert sha(folder / name / 'pointer.pt') == value
    return json.loads(cfg.read_text())['calibration']['fresh']


@torch.no_grad()
def encode(folder, base, e5, ids):
    """Compute unique windows once. No position, question or labels enter."""
    assert ids.ndim == 2 and ids.shape[1] == 8
    scales = locked(folder)
    values, signatures = [], {}
    for name, lookup, digest in features.sources(base, e5, ids):
        if name in CHECKPOINTS:
            model = pointer.Pointer(lookup).cuda()
            model.load_state_dict(torch.load(folder/name/'pointer.pt',
                                             map_location='cpu', weights_only=True))
            model.eval().requires_grad_(False)
            s = pointer.infer(model, ids)[2]
            values.append(s / np.array(scales[name], dtype='f4'))
            signatures[name] = digest
    wire, indices = fusion.combine(ids, 'bound', *values)[:2]
    assert wire.shape == (len(ids), 3, 4) and wire.dtype == np.uint8
    assert np.array_equal(pointer.unpack(wire)[0], np.take_along_axis(ids, indices, 1))
    return wire, indices, signatures


def strength(wire):
    return pointer.unpack(wire)[1].astype('f4').sum(-1)


def groups(size, width, step):
    """No padding, no repeated final group when the previous one reached the edge."""
    if not (size >= 1 and 2 <= step <= width):
        raise ValueError('Need at least one child and 2 <= step <= width')
    spans = []
    start = 0
    while True:
        spans.append(slice(start, min(start + width, size)))
        if start + width >= size:
            return spans
        start += step


def maximum(wire, step, allowed=None):
    """Re-read stored strengths at each merge. Return winning index for audit only."""
    batch, size, roles, fields = wire.shape
    assert (roles, fields) == (3, 4)
    row = np.arange(batch)[:, None]
    source = np.broadcast_to(np.arange(size), (batch, size))
    counts, reads = [size], []
    if allowed is not None:
        assert allowed.shape == source.shape and allowed.any(1).all()
    while wire.shape[1] > 1:
        v = strength(wire)
        if allowed is not None:
            v = np.where(allowed, v, -np.inf)
        spans = groups(v.shape[1], 4, step)
        take = np.stack([sl.start + v[:, sl].argmax(1) for sl in spans], 1)
        wire, source = wire[row, take], source[row, take]
        if allowed is not None:
            allowed = allowed[row, take]
        counts.append(len(spans))
        reads.append(sum(sl.stop - sl.start for sl in spans))
    return wire[:, 0], source[:, 0], dict(levels=counts, reads=reads)
