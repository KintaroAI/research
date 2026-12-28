"""Read-only C50 audit. Rebuild all three query paths and their paired scores."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from verify_cue_reliability import PRIOR, family, reconstruct
from verify_discover_groups import load
from verify_practice_selection import (BUDGETS, POLICIES as CONTROLS, average,
                                       cases_by_delta, compare, replay, score)
from verify_split_effects import SOURCE

POLICIES = (*CONTROLS, 'Novelty')


def least_sampled(eligible, labels):
    """Scan every remaining item. Python's min keeps the earliest tied item."""
    remaining = list(eligible)
    assert len(remaining) >= max(BUDGETS)
    counts = Counter()
    ids = []
    for _ in range(max(BUDGETS)):
        i = min(remaining, key=lambda j: counts[labels[j]])
        remaining.remove(i)
        counts[labels[i]] += 1
        ids.append(i)
    return ids


def trajectories(train, labels, targets, shuffle):
    order = list(range(429))
    Random(49000 + shuffle).shuffle(order)
    run = {}
    for key, deltas in targets.items():
        pool = [i for i in order if labels[i] != key]
        ids = least_sampled((i for i in pool if train[i][2] is not None), labels)
        # Replay the predetermined order with C49's sequential likelihoods.
        # Novelty screens the entire filtered pool before taking any prefix.
        novelty = replay(train, ids, deltas, active=False)
        for point in novelty['points'].values():
            point['inspected'] = len(pool)
        paths = run[key] = dict(Random=replay(train, pool, deltas, active=False),
                                Disagreement=replay(train, pool, deltas, active=True),
                                Novelty=novelty)
        assert len({p['ids'][0] for p in paths.values()}) == 1
        assert all(len(set(p['ids'])) == max(BUDGETS) for p in paths.values())
    return run


def paired(left, right):
    """Count the direction of each exact paired difference before any rounding."""
    gaps = [a['brier'] - b['brier'] for a, b in zip(left, right, strict=True)]
    return dict(wins=sum(g < 0 for g in gaps), ties=gaps.count(0), losses=sum(g > 0 for g in gaps))


def summary(runs, labels, test, families, held, budget):
    rows = {p: [score(r, p, budget, held, labels, test, families) for r in runs] for p in POLICIES}
    result = {p: average(rows[p]) for p in POLICIES}
    result.update(paired(rows['Disagreement'], rows['Random']))
    result['comparisons'] = {p: paired(rows['Novelty'], rows[p]) for p in CONTROLS}
    return result


def audit(old, prior, row, report):
    seed = old['seed']
    train, strings = reconstruct(old, prior)
    raws = [r['raw'] for r in prior['records'] if len(r['raw']) == 14]
    items = [dict(raw=s, delta=list(d), usable=y is not None)
             for s, (d, _, y) in zip(raws, train, strict=True)]
    assert sum(item['usable'] for item in items) == (273, 269)[seed]
    assert set(row) == {'seed', 'items', 'runs'} and len(row['runs']) == 32
    assert seed == prior['seed'] == row['seed']
    compare(items, row['items'], f'seed {seed}/practice')
    labels = [family(d) for d, _, _ in train]
    test = cases_by_delta(seed, strings)
    families = sorted({family(d) for d in test})
    assert len(families) == 7
    targets = {'Full': list(test), **{k: [d for d in test if family(d) == k] for k in families}}
    runs = []
    for i, actual in enumerate(row['runs']):
        run = trajectories(train, labels, targets, i)
        compare(run, actual, f'seed {seed}/shuffle {49000+i}')
        runs.append(run)
    expected = dict(seed=seed)
    for mode in ('Full', 'Held'):
        expected[mode] = {}
        for budget in BUDGETS:
            s = summary(runs, labels, test, families, mode == 'Held', budget)
            expected[mode][str(budget)] = s
            print(seed, mode, budget, 'Brier', {p: round(float(s[p]['brier']), 9) for p in POLICIES},
                  'Novelty vs controls', s['comparisons'])
    compare(expected, report, f'seed {seed}/summary')
    return expected


def decisions(results):
    for mode in ('Full', 'Held'):
        later = [r[mode][b] for r in results for b in ('32', '64')]
        useful = all(s['Novelty']['brier'] < s['Random']['brier'] for s in later)
        gaps = [s['Novelty']['brier'] - s['Disagreement']['brier'] for s in later]
        winner = ('Novelty' if max(gaps) < 0 else 'Disagreement' if min(gaps) > 0
                  else 'mixed or tied')
        print(mode, 'Novelty beats Random on all four', useful, 'head-to-head', winner)
        if mode == 'Full':
            final = [r['Full']['64']['Novelty'] for r in results]
            checks = dict(useful=useful, matches_or_beats_disagreement=max(gaps) <= 0,
                          fixed=all(f['brier'] < f['fixed'] for f in final),
                          informative=all(f['favored'] > Fraction(5, 8) for f in final),
                          neutral=all(f['confidence'] < Fraction(5, 8) for f in final))
            print('Replace Disagreement', all(checks.values()), checks)
            print('Half feedback by seed', [r['Full']['32']['Novelty']['brier'] <
                                            r['Full']['64']['Random']['brier'] for r in results])


def verify(source, prior, out):
    if not __debug__:
        raise RuntimeError('Enable assertions for verification')
    for root, digest in ((source, SOURCE), (prior, PRIOR)):
        assert sha256((root/'evidence.json').read_bytes()).hexdigest() == digest
    reports = json.loads((out/'summary.json').read_text())
    rows = zip(load(source), load(prior), load(out), reports, strict=True)
    decisions([audit(*r) for r in rows])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'prior', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    verify(**vars(parser.parse_args()))
