"""F677 independent audit. Usage: python3 spacing_audit.py OUT"""
import json
from pathlib import Path
import sys

import numpy as np

SLOTS = {7: (0, 3, 5), 8: (1, 4, 6), 9: (1, 5, 7), 10: (1, 6, 8), 11: (1, 6, 9)}
N = 3 * 2 * 3 * 768


def check(ok, why):
    if not ok:
        raise ValueError(f'F677 audit: {why}')


def reference(x, k):
    """Recover directions by locating the sole actor shared by the two transfers."""
    check(x.shape == (N, 64) and x.min() >= 0 and x.max() < 10000, 'source shape or IDs')
    stream, extra, gap, case = np.indices((3, 2, 3, 768)).reshape(4, N)
    begin = np.column_stack([8 + extra, 8 + extra + k + np.array([0, 7, 16])[gap]])
    seq = x[np.arange(N)[:, None, None], begin[:, :, None]+np.arange(k)]
    transfer = seq[:768]
    order = np.array([[0, 1], [1, 0], [0, 0]])[stream]
    check(np.array_equal(seq, transfer[case[:, None], order]), 'order, spacing or repetition')
    dot = seq[0, 0, -1]
    check(np.all(seq[:, :, -1] == dot) and np.all(seq[:, :, :-1] != dot), 'punctuation')
    left, obj, right = SLOTS[k]
    names = transfer[:, :, [left, right]]
    same = names[:, 0, :, None] == names[:, 1, None, :]
    check((same.sum((1, 2)) == 1).all(), 'handoff needs exactly one shared actor')
    check(np.all(transfer[:, 0, obj] == transfer[:, 1, obj]), 'changed item')
    check(np.unique(transfer[:, 0, obj]).size == 8, 'object panel')
    # The common actor receives in the first clause, gives in the second.
    _, receives, gives = np.nonzero(same)
    inverse = np.column_stack((receives == 0, gives == 1))
    at = np.where(inverse[:, :, None], [right, obj, left], [left, obj, right])
    gold = begin[:, :, None]+at[case[:, None], order]
    return gold, dot


def edges(x, dot):
    """Start each sentence, then add one-token offsets, then regular grid positions."""
    schedules = np.empty((N, 15), dtype=int)
    for i, row in enumerate(x):
        first = [0, *(np.flatnonzero(row[:56] == dot)+1)]
        starts = list(first)
        for candidate in [*(s+1 for s in first), *range(0, 57, 4), *range(57)]:
            if len(starts) == 15:
                break
            if candidate <= 56 and candidate not in starts:
                starts.append(candidate)
        schedules[i] = sorted(starts)
    return schedules


def verify(folder, k, report):
    with np.load(folder/f'size{k}.npz') as data:
        x, at, wire, winner = (data[key] for key in ('x', 'at', 'wire', 'winner'))
        truth, dot = reference(x, k)
        check(np.array_equal(truth, data['truth']), f'{k} role positions')
        control = edges(x, dot)
        check(np.array_equal(control, data['starts']), f'{k} punctuation schedule')
    check(wire.dtype == np.uint8 and wire.shape == (N, 57, 3, 4), 'wire size')
    check(at.shape == (N, 57, 3) and winner.shape == (N, 5, 2), 'index shapes')
    starts = np.arange(57)
    rel = at - starts[None, :, None]
    check(rel.min() >= 0 and rel.max() < 8, 'word outside originating window')
    layout = np.dtype([('word', '<u2'), ('score', '<f2')])
    records = np.frombuffer(wire.tobytes(), dtype=layout).reshape(N, 57, 3)
    rows = np.arange(N)
    check(np.array_equal(records['word'], x[rows[:, None, None], at]), 'wrong token')
    strength = records['score'].astype(np.float32).sum(-1)
    check(np.isfinite(strength).all(), 'nonfinite strength')
    eligible = ((truth.max(2)[:, :, None] - 7 <= starts) &
                (truth.min(2)[:, :, None] >= starts))
    proposed = (truth[:, :, None, :] == at[:, None, :, :]).all(3)
    check(np.all(~proposed | eligible), 'unreachable proposal')
    numbers = {}
    for i, name in enumerate(('8', '4', '2', '1', 'edges')):
        enabled = np.zeros((N, 57), dtype=bool)
        if name == 'edges':
            enabled[rows[:, None], control] = True
        else:
            enabled[:, ::int(name)] = True
        # Rank by descending total and ascending start. Mask all exact source
        # aliases of the first record before picking the best remaining one.
        scores = np.where(enabled, strength, -np.inf)
        best = scores.argmax(1)
        duplicate = (at == at[rows, best, None]).all(2)
        scores[duplicate] = -np.inf
        second = scores.argmax(1)
        check(np.isfinite(scores[rows, second]).all(), 'missing second key')
        choice = np.column_stack((best, second))
        check(np.array_equal(choice, winner[:, i]), f'{k} {name} ranks')
        reachable = (eligible & enabled[:, None]).any(2).all(1)
        available = (proposed & enabled[:, None]).any(2).all(1)
        selected = at[rows[:, None], choice]
        exact = (selected[:, :, None] == truth[:, None, :]).all(3).any(1).all(1)
        check(np.all(~exact | available), 'unavailable answer')
        groups = exact.reshape(3, 2, 3, 768)
        totals = dict(covered=int(reachable.sum()), available=int(available.sum()),
                      both=int(exact.sum()), by_stream=groups.sum((1, 2, 3)).tolist(),
                      by_gap=groups.sum((0, 1, 3)).tolist())
        for metric, value in totals.items():
            check(value == report[name][metric], f'{k} {name} {metric} expected {value}')
        numbers[name] = totals['both']
        if name == '1':
            check(reachable.sum() == (N if k < 11 else 0), 'structural ceiling')
    return numbers


def audit(out):
    report = json.loads((out/'results.json').read_text())
    for k in SLOTS:
        print('F677 verified', k, verify(out, k, report[str(k)]))


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
