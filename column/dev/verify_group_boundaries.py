"""Read-only C40 audit from original C39 histories and geometric transformations."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import accumulate
import json
from pathlib import Path
from random import Random

from verify_discover_groups import effect, load, move, read
from verify_recursive_actions import (
    CHECKS, CONTEXTS, expand, observed_windows, rewards, score_checkpoint,
)

C39 = '8a95c894cc64a8d5cc2d2983858a3941767485a24dcd43bfc030bdce80c0dbb5'
ARMS = ('Aligned', 'Recut', 'Flat')
BASELINES = {'Aligned': 'Recursive', 'Flat': 'Flat'}
EXTRA = dict(zip('defhijkl', ('AA', 'BB', 'ABA', 'ABB', 'BAA', 'BAB', 'BBA', 'BBB'), strict=True))


def histories(row, original):
    """Replay random draws and verify each symbol against primitive substrings."""
    for key in ('seed', 'buttons', 'tiles', 'trials'):
        assert row[key] == original[key], key
    assert len(row['tiles']) == 192 and len(row['trials']) == 1280
    assert set(row['cues']) == set(original['cues'])
    symbols = {**original['expansions'], **EXTRA}
    assert row['expansions'] == symbols
    links = {**original['skills'], **{k: list(effect(v)) for k, v in EXTRA.items()}}
    assert row['skills'] == links
    rng = Random(4000 + row['seed'])
    intervals = []
    histogram = Counter()
    paths = {arm: [] for arm in ARMS}
    for (path, _), recut in zip(original['trials'], row['recut'], strict=True):
        raw = expand(path, symbols)
        widths = [len(symbols[k]) for k in path]
        old = tuple(accumulate(widths, initial=0))
        rng.shuffle(widths)
        new = tuple(accumulate(widths, initial=0))
        assert len(recut) == len(path) == 6
        for k, start, end in zip(recut, new[:-1], new[1:], strict=True):
            assert symbols[k] == raw[start:end]
        assert raw == expand(recut, symbols)
        intervals.append((old, new))
        missing = sum(cut not in new for cut in old[1:-1])
        histogram[str(missing)] += 1
        paths['Aligned'].append(path)
        paths['Recut'].append(recut)
        paths['Flat'].append(raw)
    counts = dict(lost=sum(int(k)*v for k, v in histogram.items()),
                  unchanged=histogram['0'], histogram=dict(histogram))
    return paths, intervals, counts


def span_counts(cue, intervals):
    """Endpoints are absolute offsets. Use every recut window, including exterior cuts."""
    spans = Counter(all=0, both=0, width=0)
    successes = spans.copy()
    width = cue['width']
    for (old, new), i, hit in zip(intervals, cue['starts'], cue['hits'], strict=True):
        a, b = old[i], old[i+width]
        endpoints = a in new and b in new
        same = (a, b) in zip(new, new[width:])
        assert not same or endpoints
        spans.update(all=1, both=int(endpoints), width=int(same))
        if hit:
            successes.update(all=1, both=int(endpoints), width=int(same))
    return spans, successes


def frozen(row, cue, arm, winner):
    """Check compiled lookup, ordinary and donor answers against unrolled geometry."""
    symbols = row['expansions']
    test = cue['tests'][arm]
    assert test['winner'] == winner
    route = expand(winner, symbols)
    grid = effect(route)
    assert tuple(test['grid']) == grid
    probes = row['tiles']
    counts = {}
    for context in CONTEXTS:
        prefix, suffix = context[:-1].split('g')
        left = expand(prefix, symbols)
        right = expand(suffix, symbols)
        target = left + cue['target'] + right
        correct = 0
        for x, y, trial in zip(probes, probes[1:] + probes[:1], test[context], strict=True):
            tile, answer, donor = trial
            start = move(x, left)
            assert tile == move(start, route) == ''.join(map(start.__getitem__, grid))
            assert answer == read(move(tile, right), row['buttons'])
            first = move(y, left + expand(winner[0], symbols))
            assert donor == read(move(first, expand(winner[1:], symbols) + right), row['buttons'])
            assert donor != answer
            good = answer == read(move(x, target), row['buttons'])
            assert good == (grid == effect(cue['target']))
            assert good == (tile == move(start, cue['target']))
            assert good == (donor == read(move(y, target), row['buttons']))
            correct += good
        counts[context] = correct
    return counts


def audit(row, original, report):
    paths, intervals, align = histories(row, original)
    alphabets = dict(Aligned=original['expansions'], Recut=row['expansions'], Flat={'A': 'A', 'B': 'B'})
    for arm in ARMS:
        inventory = Counter(k for path in paths[arm] for k in path)
        assert report['inventory'][arm] == dict(inventory)
    features = {arm: observed_windows(paths[arm], alphabets[arm]) for arm in ARMS}
    progress = {str(n): dict.fromkeys(ARMS, 0) for n in CHECKS}
    identified = {str(n): dict.fromkeys(ARMS[:2], 0) for n in CHECKS}
    spans = Counter()
    successes = Counter()
    transfer = Counter()
    half = Counter()
    for label, cue in row['cues'].items():
        prior = original['cues'][label]
        entry = report['cues'][label]
        assert entry['target'] == cue['target'] and entry['width'] == cue['width']
        assert entry['final'] == cue['snapshots']['1280']
        for key in ('target', 'width', 'starts', 'hits'):
            assert cue[key] == prior[key]
        hits = rewards(prior, original, original['expansions'])
        seen, rewarded = span_counts(cue, intervals)
        assert report['alignment']['cues'][label] == dict(spans=dict(seen), successes=dict(rewarded))
        spans.update(seen)
        successes.update(rewarded)
        winners = {}
        for n in CHECKS:
            check = str(n)
            for arm in ARMS:
                snap = cue['snapshots'][check][arm]
                if arm in BASELINES:
                    assert snap == prior['snapshots'][check][BASELINES[arm]]
                winner, _ = score_checkpoint(hits, features[arm], n, snap)
                winners[arm] = winner
                right = effect(expand(winner, row['expansions'])) == effect(cue['target'])
                progress[check][arm] += right
                if arm != 'Flat':
                    assert snap['windows'] == n * 21
                    identified[check][arm] += right and len(winner) == cue['width']
        for arm in ARMS:
            if arm in BASELINES:
                assert cue['tests'][arm] == prior['tests'][BASELINES[arm]]
            singles = sorted(k for k in report['inventory'][arm]
                             if effect(alphabets[arm][k]) == effect(cue['target']))
            assert entry['single'][arm] == singles
            counts = frozen(row, cue, arm, winners[arm])
            for context, value in counts.items():
                assert entry['scores'][arm][context] == dict.fromkeys(('grid', 'answer', 'donor'), value)
            n = counts['guC'] + counts['wgC']
            transfer[arm] += n
            if cue['target'] == 'AA':
                half[arm] += n
        print('Cue', label, cue['target'], cue['width'], winners)
    for key, value in dict(seed=row['seed'], progression=progress, identified=identified,
                           transfer=dict(transfer), half=dict(half)).items():
        assert report[key] == value, (key, value, report[key])
    for key, value in {**align, 'spans': dict(spans), 'successes': dict(successes)}.items():
        assert report['alignment'][key] == value, (key, value, report['alignment'][key])
    print('Verified seed', row['seed'], dict(align), dict(spans), dict(successes))
    print('Transfer', dict(transfer), 'half turns', dict(half))
    return transfer, half


def verify(source, out):
    if not __debug__:
        raise RuntimeError('Enable assertions to verify the archive')
    assert sha256((source/'evidence.json').read_bytes()).hexdigest() == C39
    reports = json.loads((out/'summary.json').read_bytes())
    results = [audit(row, old, report)
               for row, old, report in zip(load(out), load(source), reports, strict=True)]
    for name, counts in zip(('transfer', 'half'), zip(*results), strict=True):
        print(name, {arm: sum(c[arm] for c in counts) for arm in ARMS})
        for first, second in zip(ARMS, ARMS[1:]):
            print(first, 'beats', second, 'on both seeds', all(c[first]-c[second] >= 384 for c in counts))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('source', 'out'):
        parser.add_argument('--'+flag, type=Path, required=True)
    verify(**vars(parser.parse_args()))
