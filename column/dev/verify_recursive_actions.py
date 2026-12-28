"""Read-only C39 reconstruction from archived trials without the production model."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from math import copysign, isclose, sqrt
from pathlib import Path
from random import Random

from verify_discover_groups import (
    MARKS, add_layout, audit_predictions, effect, load, move, prerequisites, rank, read,
)

C37 = 'fb12633620cef397e5cfcfe8e76e7c040940997f5b6e31c58185d86013441688'
CHECKS = (64, 256, 640, 1280)
GROUPS = 'uvwq'
ARMS = ('Recursive', 'Flat', 'Shuffled')
CONTEXTS = ('gC', 'guC', 'wgC')
ALL = ARMS + ('Given',)


def inherited(root, source):
    """Check promoted links, first-stage votes, primitive readout and old orbits."""
    originals, seen = prerequisites(root/'exp_00033/001_tiles', root/'exp_00035/001_balanced')
    balanced = load(root/'exp_00036/001_discovery')
    assert sha256((source/'evidence.json').read_bytes()).hexdigest() == C37
    ancestors = load(source)
    for primitive, old, prior in zip(originals, balanced, ancestors, strict=True):
        assert all(primitive[k] == old[k] == prior[k] for k in ('buttons', 'skills', 'seed'))
        buttons = prior['buttons']
        assert sorted(buttons) == list(range(36))
        assert all(tuple(prior['skills'][m]) == effect(m) for m in 'AB')
        assert prior['skills']['C'] == [36+buttons.index(i) for i in range(36)]
        paths, tiles = zip(*prior['trials'])
        assert list(tiles) == [t for _, t in old['trials']]
        assert prior['tiles'] == old['tiles']
        for tile in (*tiles, *prior['tiles']):
            add_layout(seen, tile)
        assert set(prior['cues']) == set(GROUPS)
        for key, cue in prior['cues'].items():
            target = cue['target']
            length = len(target)
            salt = 37000 + 10*prior['seed'] + GROUPS.index(key)
            rng = Random(salt)
            assert cue['starts'] == [rng.randrange(7-length) for _ in paths]
            hits = [int(effect(path[i:i+length]) == effect(target))
                    for path, i in zip(paths, cue['starts'], strict=True)]
            assert cue['hits'] == hits
            winner, _, ties, _ = rank(paths, hits, 'Pooled')
            assert winner == cue['snapshots']['1280']['Pooled']['winner']
            assert ties == 1 and len(winner) == length and effect(winner) == effect(target)
            scores = audit_predictions(cue['tests']['Pooled'], winner, target, prior['tiles'], buttons)
            assert scores['donor'] == 576
    assert len(seen) == 7936
    return ancestors, seen


def layout_check(row, ancestor, seen):
    group = {k: c['snapshots']['1280']['Pooled']['winner'] for k, c in ancestor['cues'].items()}
    assert row['expansions'] == group and row['buttons'] == ancestor['buttons']
    steps = {**ancestor['skills'], **{k: list(effect(v)) for k, v in group.items()}}
    assert row['skills'] == steps
    assert len({effect(s) for s in group.values()}) == 4
    paths, tiles = zip(*row['trials'])
    rng = Random(3900+row['seed'])
    assert list(paths) == [''.join(rng.choice(GROUPS) for _ in range(6)) for _ in range(1280)]
    for tile in (*tiles, *row['tiles']):
        assert tile.index('2') in MARKS
        add_layout(seen, tile)
    assert Counter(x.index('2') for x in row['tiles']) == Counter({k: 8 for k in MARKS})
    assert set(row['cues']) == set('012345')
    tasks = list(product(('A', 'B', 'AA'), (2, 3)))
    Random(3920+row['seed']).shuffle(tasks)
    for i, (target, width) in enumerate(tasks):
        cue = row['cues'][str(i)]
        assert (cue['target'], cue['width']) == (target, width)
        sampler = Random(39000+10*row['seed']+i)
        assert cue['starts'] == [sampler.randrange(7-width) for _ in paths]
        assert cue['shuffled'] == sampler.sample(cue['hits'], len(paths))
    assert not any(effect(t) == effect(g) for t, g in product(('A','B','AA'), group.values()))
    return group, paths


def observed_windows(paths, alphabet, checkpoints=CHECKS):
    """Pool by dihedral action and width. Keep all overlaps in a trial."""
    symmetries = [effect('A'*i+'B'*j) for i, j in product(range(4), range(2))]
    lookup = {symbol: [symmetries.index(tuple(grid[j] for j in effect(meaning)))
                       for grid in symmetries] for symbol, meaning in alphabet.items()}
    trials, names, snapshots, spellings = [], {}, {}, set()
    for path in paths:
        trial = Counter()
        for i in range(len(path)):
            state = 0
            for j in range(i, len(path)):
                state = lookup[path[j]][state]
                candidate = (j+1-i, state)
                trial[candidate] += 1
                spelling = path[i:j+1]
                spellings.add(spelling)
                if candidate not in names or spelling < names[candidate]:
                    names[candidate] = spelling
        assert sum(trial.values()) == len(path)*(len(path)+1)//2
        trials.append(trial)
        if len(trials) in checkpoints:
            snapshots[len(trials)] = (names.copy(), len(spellings))
    return trials, snapshots


def score_checkpoint(labels, features, n, snap):
    """Compute signed squared correlations with exact integer sufficient statistics."""
    trials, at = features
    reps, observed = at[n]
    wins = sum(labels[:n])
    sums = defaultdict(int)
    squares = defaultdict(int)
    joints = defaultdict(int)
    for counts, hit in zip(trials[:n], labels[:n], strict=True):
        for key, value in counts.items():
            sums[key] += value
            squares[key] += value**2
            joints[key] += hit*value
    scores = {}
    for key, name in reps.items():
        num = n*joints[key] - wins*sums[key]
        den = (n*squares[key]-sums[key]**2)*wins*(n-wins)
        scores[name] = Fraction(num*abs(num), den) if den else Fraction(0)
    maximum = max(scores.values())
    tied = [key for key, val in scores.items() if val == maximum]
    winner = min(tied, key=lambda k: (len(k), k))
    assert snap['winner'] == winner, (n, winner, snap)
    assert isclose(snap['score'], copysign(sqrt(abs(maximum)), maximum), rel_tol=0, abs_tol=1e-11)
    assert snap['ties'] == len(tied)
    assert snap['strings'] == observed
    assert snap['candidates'] == len(reps) and snap['windows'] == sum(sums.values())
    return winner, len(tied)


def expand(sequence, group):
    return ''.join(group.get(c, c) for c in sequence)


def rewards(cue, row, group):
    width, target = cue['width'], cue['target']
    buttons = row['buttons']
    expected = []
    for (path, tile), start in zip(row['trials'], cue['starts'], strict=True):
        assert 0 <= start <= 6 - width
        left = expand(path[:start], group)
        right = expand(path[start+width:], group)
        goal = read(move(tile, left+target+right), buttons)
        guess = read(move(tile, expand(path, group)), buttons)
        expected.append(int(guess == goal))
        chosen = expand(path[start:start+width], group)
        assert (guess == goal) == (effect(chosen) == effect(target))
    assert cue['hits'] == expected and Counter(cue['shuffled']) == Counter(expected)
    return expected


def test_maps(cue, row, group, arm, winner):
    target, width, buttons = cue['target'], cue['width'], row['buttons']
    test = cue['tests'][arm]
    assert winner and test['winner'] == winner
    assert set(winner) <= set('AB' if arm == 'Flat' else GROUPS)
    route = expand(winner, group)
    actual = effect(route)
    assert tuple(test['grid']) == actual
    intended = effect(target)
    if arm == 'Given':
        assert len(winner) == width and actual == intended
    correct = Counter()
    probes = row['tiles']
    for pattern in CONTEXTS:
        prefix, suffix = pattern[:-1].split('g')
        left, right = expand(prefix, group), expand(suffix, group)
        for tile, donor, trio in zip(probes, probes[1:]+probes[:1], test[pattern], strict=True):
            output, response, swap = trio
            start = move(tile, left)
            assert output == move(start, route)
            assert output == ''.join(map(start.__getitem__, test['grid']))
            assert response == read(move(output, right), buttons)
            first = move(donor, left+expand(winner[0], group))
            assert swap == read(move(first, expand(winner[1:], group)+right), buttons)
            assert swap != response
            hit = actual == intended
            assert (output == move(start, target)) == hit
            assert (response == read(move(tile, left+target+right), buttons)) == hit
            assert (swap == read(move(donor, left+target+right), buttons)) == hit
            correct[pattern] += int(hit)
    return correct


def audit(row, ancestor, seen, report):
    group, paths = layout_check(row, ancestor, seen)
    features = observed_windows(paths, group)
    flat = observed_windows([expand(p, group) for p in paths], {'A':'A', 'B':'B'})
    progression = {str(n): {arm: 0 for arm in ARMS} for n in CHECKS}
    identified = {str(n): 0 for n in CHECKS}
    transfer, half = Counter(), Counter()
    unique = True
    for name, cue in row['cues'].items():
        target, width = cue['target'], cue['width']
        hits = rewards(cue, row, group)
        entry = report['cues'][name]
        assert (entry['target'], entry['width'], entry['positives']) == (target, width, sum(hits))
        assert entry['final'] == cue['snapshots']['1280']
        winners = {}
        for n in CHECKS:
            for arm in ARMS:
                source = flat if arm == 'Flat' else features
                labels = cue['shuffled'] if arm == 'Shuffled' else hits
                snap = cue['snapshots'][str(n)][arm]
                winner, ties = score_checkpoint(labels, source, n, snap)
                winners[arm] = winner
                right = effect(expand(winner, group)) == effect(target)
                progression[str(n)][arm] += int(right)
                if arm == 'Recursive':
                    identified[str(n)] += int(right and len(winner) == width)
                    if n == 1280:
                        unique &= ties == 1
        winners['Given'] = cue['tests']['Given']['winner']
        for arm in ALL:
            counts = test_maps(cue, row, group, arm, winners[arm])
            for context in CONTEXTS:
                assert entry['scores'][context][arm] == dict.fromkeys(
                    ('grid', 'answer', 'donor'), counts[context])
            successes = counts['guC'] + counts['wgC']
            transfer[arm] += successes
            if target == 'AA':
                half[arm] += successes
        print(f"Cue {name} ({target}, {width} steps), {sum(hits)} successes", winners)
    assert transfer['Given'] == 2304 and half['Given'] == 768
    passed = (unique and identified['1280'] == 6 and transfer['Recursive'] == 2304
              and transfer['Recursive'] > transfer['Shuffled'])
    better = transfer['Recursive'] > transfer['Flat']
    half_better = half['Recursive'] > half['Flat']
    derived = dict(seed=row['seed'], progression=progression, identified=identified,
                   function=transfer['Recursive'] == 2304,
                   transfer=dict(transfer), half=dict(half), passed=passed,
                   flat_lead=better, half_lead=half_better)
    for key, value in derived.items():
        assert report[key] == value, (key, value, report[key])
    print('Seed', row['seed'], 'verified', derived)
    return derived


def verify(source, root, out):
    if not __debug__:
        raise RuntimeError('Run the audit without Python optimization')
    previous, seen = inherited(root, source)
    summary = json.loads((out/'summary.json').read_text())
    results = [audit(row, ancestor, seen, report)
               for row, ancestor, report in zip(load(out), previous, summary, strict=True)]
    assert len(seen) == 10880
    print('Total transfer /4608', {a: sum(r['transfer'][a] for r in results) for a in ALL})
    print('Half turns /1536', {a: sum(r['half'][a] for r in results) for a in ALL})
    print('Both seeds', {k: all(r[k] for r in results) for k in ('passed','flat_lead','half_lead')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('source', 'root', 'out'):
        parser.add_argument('--'+flag, type=Path, required=True)
    verify(**vars(parser.parse_args()))
