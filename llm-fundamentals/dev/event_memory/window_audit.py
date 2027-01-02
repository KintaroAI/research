"""Independent CPU recount of F675 from saved winners. Usage: window_audit.py PRIOR OUT."""
import json
from pathlib import Path
import sys

import numpy as np


def check(ok, message):
    if not ok:
        raise ValueError(f'F675 audit: {message}')


def reference(prior):
    with np.load(prior/'confirm64.npz') as archive:
        keep = archive['pos'] == 3
        x, y, template = (archive[k][keep] for k in ('x', 'y', 'template'))
    check(x.shape == (10240, 64), 'source size')
    # For each of the eight F271 renderings, recover word occurrences directly.
    slots = np.array([(1, 4, 6), (6, 4, 1)] * 3 + [(1, 5, 3), (6, 4, 0)])
    truth = 24 + slots[template]
    words = np.take_along_axis(x, truth, axis=1)
    for fields, n in [([0, 2], 32), ([1], 8)]:
        pairs = np.column_stack((y[:, fields].ravel(), words[:, fields].ravel()))
        check(np.unique(pairs, axis=0).shape == (n, 2) and np.unique(pairs[:, 1]).size == n,
              'role labels inconsistent with source tokens')
    return x, truth, words


def unpack(wire):
    check(wire.dtype == np.uint8 and wire.shape[-2:] == (3, 4), 'wire format')
    dtype = np.dtype([('token', '<u2'), ('score', '<f2')])
    payload = np.frombuffer(wire.tobytes(), dtype=dtype).reshape(wire.shape[:-1])
    check(np.isfinite(payload['score']).all(), 'nonfinite confidence')
    return payload['token'], payload['score'].astype(np.float32).sum(-1)


def schedules(x, dot):
    # All rendered clauses end with the same punctuation, even after rotation.
    ends = x[:, 7:] == dot
    check(np.all(ends == ends[:1]), 'different punctuation masks across rows')
    period = set(np.flatnonzero(ends[0]))
    mixed = period.union((0, 56))
    for start in range(0, 57, 4):
        if len(mixed) == 15:
            break
        mixed.add(start)
    check(len(mixed) == 15, 'incomplete period schedule')
    starts = {str(s): list(range(0, 57, s)) for s in (8, 4, 2, 1)}
    starts.update(period=sorted(period), period15=sorted(mixed), gated15=sorted(period))
    return starts


def audit(prior, out):
    x, base, words = reference(prior)
    dot = x[0, 7]
    check(np.all((x == dot) == (np.arange(64) % 8 == 7)), 'period ID')
    arms = json.loads((out/'results.json').read_text())['arms']
    check(set(arms) == schedules(x, dot).keys(), 'schedule list')
    totals = {key: [0, 0] for key in arms}
    row = np.arange(len(x))
    for shift in range(8):
        seq = np.concatenate((x[:, shift:], x[:, :shift]), axis=1)
        truth = base - shift
        windows = schedules(seq, dot)
        with np.load(out/f'shift{shift}.npz') as data:
            at, winner = data['at'], data['winner']
            ids, strength = unpack(data['wire'])
        check(at.shape == ids.shape == (len(x), 57, 3) and at.dtype.kind in 'iu', 'leaf shape')
        check(winner.shape == (len(x), len(windows)) and winner.dtype == np.uint8, 'roots')
        relative = at - np.arange(57)[None, :, None]
        check(relative.min() >= 0 and relative.max() < 8, 'selected outside leaf')
        check(np.array_equal(ids, seq[row[:, None, None], at]), 'wrong saved token')
        exact = (at == truth[:, None, :]).all(2)
        literal = (ids == words[:, None, :]).all(2)
        check(np.all(~exact | literal), 'source and identity disagree')
        starts = np.arange(57)
        available = ((starts <= truth.min(1)[:, None]) &
                     (starts + 8 > truth.max(1)[:, None]))
        for col, (name, allowed) in enumerate(windows.items()):
            # A flat scan of masked sums selects the earliest start on ties.
            mask = np.isin(starts, allowed)
            selected = np.where(mask, strength, -np.inf).argmax(1)
            label = f'{name} shift {shift}'
            check(np.array_equal(selected, winner[:, col]), f'{label} root start')
            source = exact[row, selected]
            answer = literal[row, selected]
            if name == '8':
                fixed = source
            counts = dict(source=source.sum(), answer=answer.sum(),
                          oracle=(exact & mask).any(1).sum(), covered=(available & mask).any(1).sum(),
                          gained=(source & ~fixed).sum(), lost=(fixed & ~source).sum())
            reported = arms[name]['shifts'][str(shift)]
            for metric, count in counts.items():
                check(reported[metric] == count, f'{label} {metric} expected {count}')
            totals[name][0] += int(source.sum())
            totals[name][1] += int((answer & ~source).sum())
    print('F675 verified 573440 root choices. [source, accidental] by schedule', totals)
    return totals


if __name__ == '__main__':
    audit(*map(Path, sys.argv[1:]))
