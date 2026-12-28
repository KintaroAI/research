"""Read-only C44 audit. Reconstruct the generator, enumerate splits and replay probes."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import accumulate, pairwise, product
import json
from math import prod
from pathlib import Path
from random import Random
from statistics import mean

from verify_discover_groups import MARKS, add_layout, effect, load, move, read
from verify_group_boundaries import frozen
from verify_learned_cuts import CODES, TOKENS, UNIT
from verify_recursive_actions import expand, observed_windows, score_checkpoint
from verify_unknown_count import RANGE, choose, enumerate_offsets, enumerate_trials, windows

SOURCE = '223c636a3402d4001cc459f0bc3b7e0042d45752dc69253e43906ea8923523f6'
CHECKS = (64, 256, 640, 1278)
ARMS = ('Infer', 'Blind', 'Known')
CASES = tuple(product((14, 15), (5, 6, 7)))
FORCED = {'14/7', '15/5'}


def case(path, symbols):
    return f'{len(expand(path, symbols))}/{len(path)}'


def generated(symbols, salt, copies):
    """Reproduce the shuffle, sampling only from the four original calls."""
    pool = {n: sorted(k for k in 'uvwq' if len(symbols[k]) == n) for n in (2, 3)}
    assert all(len(v) == 2 for v in pool.values())
    rng = Random(salt)
    order = list(CASES)*copies
    rng.shuffle(order)
    paths = []
    for length, k in order:
        triples = length - 2*k
        sizes = [2]*(k-triples) + [3]*triples
        rng.shuffle(sizes)
        paths.append(''.join(rng.choice(pool[s]) for s in sizes))
    assert Counter(case(p, symbols) for p in paths) == {f'{n}/{k}': copies for n, k in CASES}
    return paths


def button(tile, text, buttons):
    return read(move(tile, text), buttons).index('1')


def check_source(row, old, seen):
    seed, symbols = row['seed'], row['expansions']
    for key in ('seed', 'buttons', 'tiles', 'skills', 'expansions'):
        assert row[key] == old[key]
    assert {symbols[k] for k in 'uvwq'} == {'AB', 'BA', 'AAA', 'AAB'}
    assert all(symbols[key] == word for key, word in CODES.items())
    assert all(tuple(row['skills'][k]) == effect(v) for k, v in symbols.items())
    assert row['skills']['C'] == [36+row['buttons'].index(i) for i in range(36)]
    paths, tiles = zip(*row['trials'])
    assert list(tiles) == [tile for _, tile in old['trials'][:CHECKS[-1]]]
    assert list(paths) == generated(symbols, 4400+seed, 213)
    probes = row['probes']['paths']
    assert probes == generated(symbols, 4410+seed, 32)
    for tile in (*tiles, *row['tiles']):
        assert tile.index('2') in MARKS
        add_layout(seen, tile)
    assert set(row['cues']) == set(old['cues']) == set('012345')
    for name, cue in row['cues'].items():
        for field in ('target', 'width'):
            assert cue[field] == old['cues'][name][field]
        width = cue['width']
        for salt, stream, key in ((44000, paths, 'starts'), (44100, probes, 'probe_starts')):
            rng = Random(salt + 10*seed + int(name))
            assert cue[key] == [rng.randrange(len(p)-width+1) for p in stream]
        for (p, tile), start, hit in zip(row['trials'], cue['starts'], cue['hits'], strict=True):
            ideal = expand(p[:start], symbols) + cue['target'] + expand(p[start+width:], symbols)
            original = expand(p, symbols)
            equal = button(tile, original, row['buttons']) == button(tile, ideal, row['buttons'])
            assert hit == equal == (effect(ideal) == effect(original))
    return paths


def spelled(text):
    patterns, _ = enumerate_offsets(len(text))
    return {k: [''.join(TOKENS[text[a:b]] for a, b in pairwise(offsets)) for offsets in layouts]
            for k, layouts in patterns.items()}


def known(text, size, weights, tie):
    """One conditional update. All patterns at fixed k share the same normalizer."""
    values = {p: prod(weights[key] for key in p) for p in spelled(text)[size]}
    path, ties = choose(values, tie)
    mass = sum(values.values())
    uses = Counter()
    for p, value in values.items():
        for key in p:
            uses[key] += value
    assert sum(uses.values()) == mass*size
    for key, v in uses.items():
        weights[key] += (2*UNIT*v + mass)//(2*mass)
    return path, 1, ties, [int(k == size) for k in range(5, 8)]


def split_stats(p, q, symbols, fresh, cues, index):
    x, y = [list(accumulate((len(symbols[t]) for t in s), initial=0)) for s in (p, q)]
    assert x[-1] == y[-1]
    same, correct = x == y, len(x) == len(y)
    values = Counter(all=1, fresh=int(fresh), fresh_exact=int(fresh and same),
                     fresh_correct=int(fresh and correct), exact=int(same), correct=int(correct),
                     cuts=len(set(x[1:-1]) & set(y[1:-1])), proposed=len(y)-2, original=len(x)-2,
                     under=int(len(q) < len(p)), over=int(len(q) > len(p)))
    for cue in cues.values():
        start, width, hit = cue['starts'][index], cue['width'], cue['hits'][index]
        kept = (x[start], x[start+width]) in zip(y, y[width:])
        values.update(spans=kept, successful_spans=kept and hit, successes=hit)
    return values


def check_counts(actual, expected):
    for k, v in expected.items():
        assert actual[k] == v, (k, actual[k], v)


def training(row, paths, report):
    symbols, seed = row['expansions'], row['seed']
    raw = [expand(p, symbols) for p in paths]
    streams = {arm: row[arm.lower()] for arm in ARMS}
    assert all(len(v) == len(paths) for v in streams.values())
    by_case = {arm: {f'{n}/{k}': Counter() for n, k in CASES} for arm in ARMS}
    totals = {arm: Counter() for arm in ARMS}
    rng = Random(4300+seed)
    conditioned = dict.fromkeys(CODES, UNIT)
    seen, edges = set(), 0
    for i, (p, text, result) in enumerate(zip(paths, raw, enumerate_trials(raw, seed), strict=True)):
        decisions, weights, cost = result
        edges += cost
        rng.randrange(RANGE)  # Shared count draw, unused by Known.
        decisions['Known'] = known(text, len(p), conditioned, rng.randrange(RANGE))
        for arm, (q, ties, ways, probs) in decisions.items():
            log = row['parses'][arm]
            assert streams[arm][i] == q, (seed, i+1, arm, streams[arm][i], q)
            assert expand(q, CODES) == text
            assert (log['count_ties'][i], log['ties'][i], log['posterior'][i]) == (ties, ways, probs)
            stats = split_stats(p, q, symbols, text not in seen, row['cues'], i)
            by_case[arm][case(p, symbols)].update(stats)
            totals[arm].update(stats)
            if i+1 in CHECKS:
                key = str(i+1)
                assert log['weights'][key] == (conditioned if arm == 'Known' else weights)
                check_counts(report['segmentation'][arm][key], totals[arm])
        seen.add(text)
    for arm, choices in streams.items():
        log = row['parses'][arm]
        assert set(log['weights']) == set(map(str, CHECKS))
        assert all(len(log[k]) == len(paths) for k in ('ties', 'count_ties', 'posterior'))
        assert log['edges'] == edges
        costs = dict(windows=sum(windows(len(p)) for p in choices), padded=28*len(paths),
                     updates=8*7*len(paths)*len(row['cues']))
        assert log['cost'] == costs
        assert Counter(''.join(choices)) == report['inventory'][arm]
        print('Seed', seed, arm, 'costs', costs, 'edges', edges, 'totals', dict(totals[arm]))
    return by_case, streams


def frozen_choice(text, weights, arm, draws, hint=None, diagnostics=None):
    """No updates or future inputs. Only Known gets the optional size."""
    totals = Counter()
    for k, word in CODES.items():
        totals[len(word)] += weights[k]
    probs = {k: Fraction(v, totals[len(CODES[k])]) for k, v in weights.items()}
    scores = {k: {p: prod(probs[t] for t in p) for p in alternatives}
              for k, alternatives in spelled(text).items()}
    evidence = {k: mean(d.values()) for k, d in scores.items()}
    if arm == 'Known':
        assert hint in scores
        size = hint
    else:
        assert hint is None
        size, _ = choose(dict.fromkeys(evidence, 1) if arm == 'Blind' else evidence, draws[0])
    if diagnostics is not None:
        diagnostics.update({k: (float(v / sum(evidence.values())), float(max(scores[k].values())),
                                len(scores[k])) for k, v in evidence.items()})
    paths = scores[size]
    path, _ = choose(dict.fromkeys(paths, 1) if arm == 'Blind' else paths, draws[1])
    return path


def probes(row, report, by_case):
    symbols, seed = row['expansions'], row['seed']
    samples = row['probes']
    rng = Random(4420+seed)
    # Retrospective only. Probe layouts are held out, but action strings may repeat.
    training_strings = {expand(p, symbols) for p, _ in row['trials']}
    # Hindsight ceiling for a fixed classifier using only move totals. True
    # counts enter only this separate evaluation after the archived choices.
    totals = {k: defaultdict(Counter) for k in ('all', 'absent')}
    absent = set()
    for arm in ARMS:
        assert len(samples[arm.lower()]) == 192
        for c in row['cues'].values():
            assert len(c['probe_buttons'][arm]) == 192
    breakdown = {arm: Counter() for arm in ARMS}
    for i, (path, tile) in enumerate(zip(samples['paths'], row['tiles'], strict=True)):
        draws = rng.randrange(RANGE), rng.randrange(RANGE)
        text = expand(path, symbols)
        reused = text in training_strings
        key = (len(text), text.count('B'))
        totals['all'][key][len(path)] += 1
        if not reused:
            totals['absent'][key][len(path)] += 1
            absent.add(text)
        for arm in ARMS:
            weights = row['parses'][arm]['weights'][str(CHECKS[-1])]
            detail = {} if arm == 'Infer' else None
            q = frozen_choice(text, weights, arm, draws, len(path) if arm == 'Known' else None, detail)
            assert samples[arm.lower()][i] == q and expand(q, CODES) == text
            stats = by_case[arm][case(path, symbols)]
            same = [symbols[k] for k in path] == [symbols[k] for k in q]
            if arm == 'Infer' and not same:
                print('Seed', seed, 'probe', i+1, 'reused', reused,
                      'true', [symbols[t] for t in path], 'inferred', [symbols[t] for t in q],
                      'by count (posterior, maximum product, number of patterns)', detail)
            breakdown[arm].update(count=len(path) == len(q), exact=same, reused=reused,
                                  exact_on_reused=same and reused)
            for cue in row['cues'].values():
                left, width = cue['probe_starts'][i], cue['width']
                right = left + width
                winner = cue['snapshots'][str(CHECKS[-1])][arm]['winner']
                target = expand(path[:left], symbols) + cue['target'] + expand(path[right:], symbols)
                expected = button(tile, target, row['buttons'])
                missing = right > len(q)
                computed = -1
                if not missing:
                    predicted = expand(q[:left] + winner + q[right:], symbols)
                    computed = button(tile, predicted, row['buttons'])
                assert computed == cue['probe_buttons'][arm][i], (seed, i, arm, computed)
                ok = computed == expected
                stats.update(probe_total=1, probe_missing=missing, probe_correct=ok)
                breakdown[arm].update(correct=ok, missing=missing, correct_on_exact=same and ok,
                                      correct_on_reused=reused and ok)
    print('Seed', seed, 'distinct probe strings absent in training', len(absent))
    for name, bins in totals.items():
        print('Seed', seed, name, 'best fixed order-blind count given probe labels',
              sum(max(v.values()) for v in bins.values()), 'of', sum(map(Counter.total, bins.values())))
    for arm in ARMS:
        assert set(report['strata'][arm]) == set(by_case[arm])
        for key, values in by_case[arm].items():
            assert values['all'] == 213 and values['probe_total'] == 192
            check_counts(report['strata'][arm][key], values)
        print('Seed', seed, arm, 'frozen split and button diagnostics', dict(breakdown[arm]))


def operations(row, streams, report):
    symbols = row['expansions']
    features = {a: observed_windows(s, symbols, CHECKS) for a, s in streams.items()}
    progress = {str(n): dict.fromkeys(ARMS, 0) for n in CHECKS}
    widths = {str(n): dict.fromkeys(ARMS, 0) for n in CHECKS}
    transfer, half = Counter(), Counter()
    for name, cue in row['cues'].items():
        target = effect(cue['target'])
        entry = report['cues'][name]
        assert (entry['target'], entry['width']) == (cue['target'], cue['width'])
        assert entry['final'] == cue['snapshots'][str(CHECKS[-1])]
        assert set(cue['snapshots']) == set(progress)
        for arm in ARMS:
            for key in progress:
                snap = cue['snapshots'][key][arm]
                winner, _ = score_checkpoint(cue['hits'], features[arm], int(key), snap)
                ok = effect(expand(winner, symbols)) == target
                progress[key][arm] += ok
                widths[key][arm] += ok and len(winner) == cue['width']
            singles = sorted(k for k in report['inventory'][arm] if effect(symbols[k]) == target)
            assert entry['single'][arm] == singles
            counts = frozen(row, cue, arm, winner)
            for ctx, value in counts.items():
                assert entry['scores'][arm][ctx] == dict.fromkeys(('grid', 'answer', 'donor'), value)
            total = counts['guC'] + counts['wgC']
            transfer[arm] += total
            if cue['target'] == 'AA':
                half[arm] += total
    assert report['progression'] == progress and report['identified'] == widths
    assert report['transfer'] == dict(transfer) and report['half'] == dict(half)
    print('Seed', row['seed'], 'effects', progress, 'transfer', dict(transfer), 'half', dict(half))


def decision(report, strata):
    """Compare exact fractions, with equal weight for each applicable stratum."""
    def macro(arm, key):
        return mean(Fraction(s[key], s['fresh']) for label, s in strata[arm].items()
                    if key == 'fresh_correct' or label not in FORCED)

    def by_length(arm, n):
        return sum(strata[arm][f'{n}/{k}']['correct'] for k in (5, 6, 7))

    def buttons(arm):
        return sum(v['probe_correct'] for v in strata[arm].values())

    for arm in ARMS:
        print(arm, 'count correct at 14, 15', by_length(arm, 14), by_length(arm, 15),
              'macro fresh count and unforced exact', float(macro(arm, 'fresh_correct')),
              float(macro(arm, 'fresh_exact')), 'buttons', buttons(arm))
    count = all(by_length('Infer', n) > max(213, by_length('Blind', n)) for n in (14, 15))
    progress, transfer = report['progression']['256'], report['transfer']
    return dict(count=count and macro('Infer', 'fresh_correct') > macro('Blind', 'fresh_correct'),
                boundaries=macro('Infer', 'fresh_exact') > macro('Blind', 'fresh_exact'),
                early=progress['Infer'] > progress['Blind'] and transfer['Infer'] >= transfer['Blind'],
                final=transfer['Infer'] >= transfer['Blind']+384, full=transfer['Infer'] == 2304,
                substitution=buttons('Infer') > buttons('Blind'))


def verify(source, out):
    if not __debug__:
        raise RuntimeError('Enable assertions for verification')
    assert sha256((source/'evidence.json').read_bytes()).hexdigest() == SOURCE
    reports = json.loads((out/'summary.json').read_bytes())
    seen, results = set(), []
    for row, old, report in zip(load(out), load(source), reports, strict=True):
        assert row['seed'] == report['seed']
        paths = check_source(row, old, seen)
        strata, streams = training(row, paths, report)
        operations(row, streams, report)
        probes(row, report, strata)
        results.append(decision(report, strata))
        print('Seed', row['seed'], 'planned tests', results[-1])
    assert len(seen) == 2*(CHECKS[-1]+192)
    print('Passed on both seeds', {key: all(v[key] for v in results) for key in results[0]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    verify(**vars(parser.parse_args()))
