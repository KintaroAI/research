"""F00048 final-state spot checks using literal byte strings and full distributions.

Only the original S and G texts enter the audit. The implementation under test
supplies the six scores for each of 27 possible answers to every sampled context.
"""
from collections import Counter
import math
import random

import numpy as np


ALPHABET = b' abcdefghijklmnopqrstuvwxyz'
ARMS = ('flat4', 'flat8', 'tree4', 'tree8', 'repeat', 'counts')
SEED = 2748


def _positions(raw, seed):
    """Keep both endpoints and a fixed random sample of interior positions."""
    if len(raw) <= 8:
        raise ValueError('Expected at least one eight-character history and target')
    middle = range(9, len(raw)-1)
    interior = random.Random(seed).sample(middle, min(126, len(middle)))
    return sorted({8, len(raw)-1, *interior})


def _tallies(train, contexts):
    # Literal suffixes, including b'' at the root. Only retain sampled branches.
    tables = [{ctx[8-depth:]: Counter() for ctx in contexts} for depth in range(9)]
    for name in 'SG':
        raw = train[name]
        if set(raw).difference(ALPHABET):
            raise ValueError('Training text outside the normalized alphabet')
        tables[0][b''].update(raw[8:])
        for depth, table in enumerate(tables[1:], 1):
            for i in range(8, len(raw)):
                counter = table.get(raw[i-depth:i])
                if counter is not None:
                    counter[raw[i]] += 1
    assert tables[0][b''].total() == sum(len(train[k])-8 for k in 'SG')
    return tables


def _expected(ctx, tables, factor=1):
    # Use mixtures of empirical distributions and their parents to avoid
    # copying a single-answer implementation of the interpolation formula.
    result = {}
    for passes in (1, 4):
        prior = np.full(27, 1/27, dtype=np.float64)
        for depth, table in enumerate(tables):
            counts = table[ctx[8-depth:]]
            freq = np.array([counts[c] for c in ALPHABET], dtype=np.float64) * passes
            total = freq.sum()
            distinct = factor * len(counts)
            if distinct:
                empirical = freq/total
                prior = (total/(total+distinct))*empirical + (distinct/(total+distinct))*prior
            if depth in (4, 8):
                flat = (freq+.1) / (freq+.1).sum()
                if passes == 1:
                    result[f'flat{depth}'] = flat
                    result[f'tree{depth}'] = prior
                elif depth == 4:
                    result['counts'] = flat
                else:
                    result['repeat'] = prior
    for arm in ARMS:
        p = result[arm]
        assert (p > 0).all() and abs(math.fsum(p)-1.) < 1e-13
    return result


def audit(train, probes, score, factor=1):
    """Check every answer for up to 128 probe positions per source, with no updates."""
    positions = {name: _positions(probes[name], SEED+i) for i, name in enumerate('SG')}
    histories = {name: [probes[name][i-8:i] for i in positions[name]] for name in 'SG'}
    tables = _tallies(train, histories['S'] + histories['G'])
    report = dict(seed=SEED, answers_per_context=27, probes={})
    worst = dict(bits=0., probability=0., normalization=0.)
    for name in 'SG':
        contexts = histories[name]
        inputs = [[ALPHABET.index(c) for c in ctx] for ctx in contexts]
        rows = np.repeat(np.asarray(inputs, dtype=np.int64), 27, axis=0)
        targets = np.tile(np.arange(27, dtype=np.int64), len(inputs))
        observed = score(np.column_stack((rows, targets)))
        expected = [_expected(ctx, tables, factor) for ctx in contexts]
        checks = {}
        for arm in ARMS:
            bits = observed[arm]
            assert bits.shape == targets.shape and bits.dtype == np.float64, (name, arm)
            assert np.isfinite(bits).all() and (bits >= 0).all(), (name, arm)
            costs = bits.reshape(-1, 27)
            actual = np.exp2(-costs)
            ref = np.stack([r[arm] for r in expected])
            err = dict(bits=float(np.abs(costs + np.log2(ref)).max()),
                       probability=float(np.abs(actual-ref).max()),
                       normalization=float(np.abs(actual.sum(axis=1)-1).max()))
            assert err['bits'] < 1e-10 and err['probability'] < 1e-12, (name, arm, err)
            assert err['normalization'] < 1e-12, (name, arm, err)
            checks[arm] = err
            for k, value in err.items():
                worst[k] = max(worst[k], value)
        seen = [sum(bool(table[ctx[8-i:]]) for ctx in contexts)
                for i, table in enumerate(tables)]
        report['probes'][name] = dict(positions=positions[name], seen_per_depth=seen,
                                      distributions=len(contexts)*len(ARMS), max_errors=checks)
    report['worst'] = worst
    return report
