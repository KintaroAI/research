"""Independent CPU recount of F676 using only the saved source data and leaf messages."""
import json
from pathlib import Path
import sys

import numpy as np


def check(ok, reason):
    if not ok:
        raise ValueError(f'F676 audit: {reason}')


def unpack(wire):
    check(wire.dtype == np.uint8 and wire.shape[-2:] == (3, 4), '12-byte wire')
    raw = np.frombuffer(wire.tobytes(), dtype=[('word', '<u2'), ('score', '<f2')])
    x = raw.reshape(wire.shape[:-1])
    check(np.isfinite(x['score']).all(), 'nonfinite confidence')
    return x['word'], x['score'].astype(np.float32).sum(-1)


def source(prior):
    """Recover token identities from F674, then fill templates from other actor rows."""
    with np.load(prior/'confirm64.npz') as z:
        rows = z['pos'] == 3
        x, y, t = (z[field][rows] for field in ('x', 'y', 'template'))
    check(x.shape == (10240, 64), 'source row set')
    offsets = np.array([(1, 4, 6), (6, 4, 1)] * 3 + [(1, 5, 3), (6, 4, 0)])
    leaves = x.reshape(len(x), 8, 8)
    first = leaves[:, 3]
    words = np.take_along_axis(first, offsets[t], axis=1)
    names = np.empty(32, dtype=int)
    names[y[:, 0]] = words[:, 0]
    check(np.array_equal(names[y[:, ::2]], words[:, ::2]), 'source name dictionary')
    other = (t+3) % 8
    prototypes = first[[np.flatnonzero(t == i)[0] for i in range(8)]]
    second = prototypes[other]
    changed = np.column_stack((words[:, 2], words[:, 1], names[(y[:, 0]+1) % 32]))
    np.put_along_axis(second, offsets[other], changed, axis=1)
    filler = np.delete(leaves, [3, 5], axis=1)
    return filler, np.stack((first, second), 1), np.stack((offsets[t], offsets[other]), 1), y[:, 1]


def assemble(inputs, stream, start, recursive):
    filler, events, offsets, objects = inputs
    if recursive:
        filler, events, offsets = (v[objects == 0] for v in (filler, events, offsets))
        check(len(filler) == 1280, 'recursive subset')
    roles = {'forward': [0, 1], 'reverse': [1, 0], 'repeat': [0, 0]}[stream]
    loc = np.array([start, start+2])
    data = np.empty((len(filler), 8, 8), dtype=int)
    data[:, loc] = events[:, roles]
    data[:, np.delete(np.arange(8), loc)] = filler
    return data.reshape(-1, 64), offsets[:, roles] + 8*loc[None, :, None]


def check_inputs(z, seq, truth, step):
    ids, scores = unpack(z['wire'])
    at = z['at'].astype(int)
    check(np.array_equal(z['x'], seq) and np.array_equal(z['truth'], truth), 'panel provenance')
    check(at.shape == ids.shape == (len(seq), 56//step+1, 3), 'leaf dimensions')
    local = at - step*np.arange(scores.shape[1])[None, :, None]
    check(local.min() >= 0 and local.max() < 8, 'selected outside source')
    check(np.array_equal(ids, seq[np.arange(len(seq))[:, None, None], at]), 'selected token')
    return scores, at, ids


def local_best(scores, width, starts):
    """Take two children in each eligible block, breaking tied block sums by start."""
    choices, weights = [], []
    for start in starts:
        order = np.argsort(-scores[:, start:start+width], axis=1, kind='stable')[:, :2]+start
        weights.append(np.take_along_axis(scores, order, axis=1).sum(1))
        choices.append(order)
    group = np.argmax(np.column_stack(weights), axis=1)
    return np.stack(choices, axis=1)[np.arange(len(scores)), group]


def path_count(n):
    """Count paths per raw leaf when groups of four advance by two until the tail."""
    counts = np.eye(n, dtype=int)
    while len(counts) > 1:
        num = 1 + (max(0, len(counts)-4)+1)//2
        counts = np.stack([counts[2*i:2*i+4].sum(0) for i in range(num)])
    return counts[0]


def global_best(scores, rule, at, ids, parent):
    # Fixed equivalence classes reduce by max. The best distinct runner-up
    # is the best remaining raw leaf outside the winner's class.
    rows = np.arange(len(scores))
    top = scores.argmax(1)
    if rule in ('none', 'window'):
        forbidden = top[:, None] == np.arange(scores.shape[1])
    else:
        key = ids if rule == 'words' else at
        forbidden = (key == key[rows, top, None]).all(2)
    check((~forbidden).any(1).all(), 'no second key')
    runner = np.where(forbidden, -np.inf, scores).argmax(1)
    if rule == 'none' and parent == 'overlap':
        # Without deduplication the highest leaf occupies both slots if
        # it has at least two paths. Local top-two truncation preserves this.
        shared = path_count(scores.shape[1])[top] >= 2
        runner[shared] = top[shared]
    return np.column_stack((top, runner))


def measure(at, truth, indices, saved, report, i, label):
    check(np.array_equal(indices, saved), f'{label}/{i} rank mismatch')
    selected = at[np.arange(len(at))[:, None], indices]
    ordered = np.sort(indices, axis=1)
    in_order = at[np.arange(len(at))[:, None], ordered]
    correct = (in_order == truth).all((1, 2))
    check(report['both'][i] == int(correct.sum()), f'{label}/{i} occurrence count')
    return int(correct.sum()), int((selected[:, 0] == selected[:, 1]).all(1).sum())


def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in ('x', 'truth', 'wire', 'at', 'winner')}


def audit(prior, out):
    inputs = source(prior)
    report = json.loads((out/'results.json').read_text())
    groups = dict(disjoint=[0, 4], matched=[0, 1, 4], overlap=[0, 2, 4], flat=[0])
    local = load(out/'local.npz')
    for j, stream in enumerate(('forward', 'reverse')):
        for i in range(6):
            seq, truth = assemble(inputs, stream, i, False)
            z = {k: v[j, i] for k, v in local.items()}
            score, at, _ = check_inputs(z, seq, truth, 8)
            for col, (mode, starts) in enumerate(groups.items()):
                ranks = local_best(score, 8 if mode == 'flat' else 4, starts)
                measure(at, truth, ranks, z['winner'][:, col],
                        report['local'][stream][mode], i, stream+'/'+mode)
    rec = load(out/'recursive.npz')
    for j, stream in enumerate(('forward', 'reverse', 'repeat')):
        x, ref = assemble(inputs, stream, 3, True)
        for i in range(8):
            seq, truth = np.roll(x, -i, axis=1), ref-i
            z = {k: v[j, i] for k, v in rec.items()}
            score, at, ids = check_inputs(z, seq, truth, 2)
            for a, mode in enumerate(('flat', 'disjoint', 'overlap')):
                for b, rule in enumerate(('none', 'window', 'words', 'source')):
                    ranks = global_best(score, rule, at, ids, mode)
                    measure(at, truth, ranks, z['winner'][:, a, b],
                            report['recursive'][stream][mode][rule], i, f'{stream}/{mode}/{rule}')
    print('F676 audit passed: both local orders, all placements, streams, shifts and duplicate rules')


if __name__ == '__main__':
    audit(*map(Path, sys.argv[1:]))
