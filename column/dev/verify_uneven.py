"""Read-only C37 audit. Recreate sampling, credit, ranking and transfer without the learner."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from math import isclose
from pathlib import Path
from random import Random

from verify_discover_groups import (
    ALL, ARMS, MARKS, QUERIES, TARGETS, add_layout, audit_predictions, effect,
    load, move, rank, read,
)

C36 = 'de9e4e8c1f2d44612289c9d8f5f6a66e8c8e9d0b71b384982a57a489fb3b0121'
CHECKS = (64, 256, 640, 1280)
CUES = 'uvwq'


def audit_design(row, old, seen):
    for k in ('seed', 'skills', 'tiles', 'buttons'):
        assert row[k] == old[k], k
    seed = row['seed']
    assert set(row['cues']) == set(CUES)
    assert {r['target'] for r in row['cues'].values()} == TARGETS
    assert all(row['cues'][k]['target'] == old['cues'][k]['target'] for k in CUES)
    assert all(tuple(row['skills'][k]) == effect(k) for k in 'AB')
    assert sorted(row['buttons']) == list(range(36))
    assert row['skills']['C'] == [36+row['buttons'].index(i) for i in range(36)]
    paths, tiles = zip(*row['trials'])
    assert list(tiles) == [x for _, x in old['trials']]
    rng = Random(3700+seed)
    options = [''.join(p) for p in product('AB', repeat=6)]
    assert list(paths) == [rng.choice(options) for _ in range(1280)]
    for tile in (*tiles, *row['tiles']):
        add_layout(seen, tile)
        assert tile.index('2') in MARKS
    assert Counter(t.index('2') for t in row['tiles']) == Counter({i: 8 for i in MARKS})
    coverage = {}
    for n in CHECKS:
        counts = Counter(paths[:n])
        coverage[str(n)] = dict(paths=len(counts), least=min(counts[s] for s in options),
                                most=max(counts.values()), cells={})
    return paths, tiles, coverage


def audit_stream(seed, key, rec, paths, tiles, buttons, coverage):
    target = rec['target']
    width = len(target)
    positions = 7-width
    salt = 37000+10*seed+CUES.index(key)
    rng = Random(salt)
    starts = [rng.randrange(positions) for _ in paths]
    assert rec['starts'] == starts
    bits = []
    for path, tile, start in zip(paths, tiles, starts, strict=True):
        intended = path[:start]+target+path[start+width:]
        hit = int(read(move(tile, path), buttons) == read(move(tile, intended), buttons))
        assert hit == (effect(path[start:start+width]) == effect(target))
        bits.append(hit)
    assert bits == rec['hits']
    sham = Random(salt+1000).sample(bits, len(bits))
    assert sham == rec['shuffled']
    print(f'{key} {target}, positives {sum(bits)}, possible path/position cells {64*positions}')
    winners = {}
    for n in CHECKS:
        coverage[str(n)]['cells'][key] = len(set(zip(paths[:n], starts[:n], strict=True)))
        winners[n] = {}
        for arm in ARMS:
            labels = sham if arm == 'Shuffled' else bits
            win, value, ties, count = rank(paths[:n], labels[:n], arm)
            snap = rec['snapshots'][str(n)][arm]
            assert win == snap['winner'], (seed, key, arm, n, win, snap)
            assert isclose(value, snap['score'], rel_tol=0, abs_tol=1e-11)
            assert ties == snap['ties'] and count == snap['candidates']
            assert snap['windows'] == n*(5 if arm == 'Pairs' else 21)
            winners[n][arm] = win
    return winners


def audit_seed(row, old, report, seen):
    seed, buttons, probes = row['seed'], row['buttons'], row['tiles']
    paths, tiles, coverage = audit_design(row, old, seen)
    totals = {arm: Counter() for arm in ALL}
    explicit = {str(n): Counter() for n in CHECKS}
    effects = {str(n): Counter() for n in CHECKS}
    lengths = {str(n): Counter() for n in CHECKS}
    unambiguous = True
    for key, rec in row['cues'].items():
        winners = audit_stream(seed, key, rec, paths, tiles, buttons, coverage)
        target = rec['target']
        for n, arms in winners.items():
            for arm, path in arms.items():
                correct = effect(path) == effect(target)
                explicit[str(n)][arm] += path == target
                effects[str(n)][arm] += correct
                lengths[str(n)][arm] += correct and len(path) == len(target)
        final = rec['snapshots']['1280']
        unambiguous &= final['Pooled']['ties'] == 1
        entry = report['by_cue'][key]
        assert entry['target'] == target and entry['positives'] == sum(rec['hits'])
        assert entry['final'] == final
        choices = dict(winners[1280], Constant='AB', Given=target)
        for arm, winner in choices.items():
            counts = audit_predictions(rec['tests'][arm], winner, target, probes, buttons)
            for q in QUERIES:
                assert entry['scores'][q][arm] == dict.fromkeys(('board','exact','donor'), counts[q])
            assert counts['donor'] == sum(counts[q] for q in QUERIES)
            totals[arm].update(counts)
    assert all(totals['Given'][q] == 768 for q in QUERIES)
    transfer = {a: v['gAC']+v['BgC'] for a, v in totals.items()}
    exact = all(totals['Pooled'][q] == 768 for q in QUERIES)
    passed = (unambiguous and lengths['1280']['Pooled'] == 4 and exact
              and transfer['Pooled'] > max(transfer[k] for k in ('Pairs','Shuffled','Constant')))
    lead = transfer['Pooled'] > transfer['Separate']
    early = all(lengths[n]['Pooled'] > lengths[n]['Separate'] for n in ('256','640'))
    assert report['seed'] == seed and report['trials'] == 1536
    assert report['progression'] == lengths and report['transfer'] == transfer
    assert report['effects'] == effects and report['literal'] == explicit
    assert report['coverage'] == coverage
    assert report['passed'] == passed and report['pooling_lead'] == lead and report['early_lead'] == early
    print(f'Seed {seed} coverage', coverage)
    print(f'Seed {seed} exact spelling, effect, effect+length at {CHECKS}')
    for arm in ARMS:
        print(arm, [(explicit[k][arm], effects[k][arm], lengths[k][arm]) for k in lengths])
    print('Transfer /1536', transfer)
    return transfer, (passed, lead, early)


def verify(source, out):
    if not __debug__:
        raise RuntimeError('Run the auditor without Python optimization')
    assert sha256((source/'evidence.json').read_bytes()).hexdigest() == C36
    summary = json.loads((out/'summary.json').read_text())
    seen = set()
    overall, gates = Counter(), []
    for row, old, report in zip(load(out), load(source), summary, strict=True):
        counts, flags = audit_seed(row, old, report, seen)
        overall.update(counts)
        gates.append(flags)
    assert len(seen) == 2944
    print('Transfer /3072', dict(overall))
    print('Recovery, final pooling lead, early pooling lead', [all(x) for x in zip(*gates)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('source', 'out'):
        parser.add_argument('--'+flag, type=Path, required=True)
    verify(**vars(parser.parse_args()))
