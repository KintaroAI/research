"""Read-only C36 audit. Reconstruct rewards and choices from geometry and path counts."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from math import copysign, isclose, sqrt
from pathlib import Path


ARMS = ('Pooled', 'Separate', 'Pairs', 'Shuffled')
ALL = ARMS + ('Constant', 'Given')
QUERIES = ('gC', 'gAC', 'BgC')
TARGETS = {'AB', 'BA', 'AAA', 'AAB'}
MARKS = {6*i+j for i, j in product(range(6), repeat=2) if i not in (j, 5-j)}


def load(root):
    for line in (root/'SHA256SUMS').read_text().splitlines():
        digest, name = line.split()
        assert sha256((root/name).read_bytes()).hexdigest() == digest, name
    rows = json.loads((root/'evidence.json').read_text())
    assert [r['seed'] for r in rows] == [0, 1]
    return rows


@lru_cache(None)
def effect(path):
    """Return the source indices in destination order using integer coordinates."""
    grid = [None]*36
    assert set(path) <= {'A', 'B'}
    for source in range(36):
        i, j = divmod(source, 6)
        for op in path:
            i, j = (j, 5-i) if op == 'A' else (i, 5-j)
        grid[6*i+j] = source
    return tuple(grid)


def move(tile, path):
    return ''.join(map(tile.__getitem__, effect(path)))


def read(tile, buttons):
    k = buttons[tile.index('2')]
    return '0'*k + '1' + '0'*(35-k)


def add_layout(seen, tile):
    assert len(tile) == 36 and set(tile) <= set('012') and tile.count('2') == 1
    rep = min(move(tile, 'A'*r + 'B'*s) for r, s in product(range(4), range(2)))
    assert rep not in seen, "repeated layout up to symmetry"
    seen.add(rep)


def prerequisites(tiles, balanced):
    seen = set()
    original, groups = load(tiles), load(balanced)
    for before, row in zip(original, groups, strict=True):
        for lesson in before['demos'].values():
            for tile in lesson:
                add_layout(seen, tile)
        for tile in before['check']:
            add_layout(seen, tile)
        for stage in ('base', 'extended'):
            for tile in before[stage]['tiles']:
                add_layout(seen, tile)
            for _, tile, _ in before[stage]['lessons']:
                add_layout(seen, tile)
        for _, tile in row['lessons']:
            add_layout(seen, tile)
        for tile in row['tiles']:
            add_layout(seen, tile)
        assert len(row['cells']) == 4
        assert {(r['order'][0], r['meaning']['u']) for r in row['cells']} == set(
            product(('AB', 'BA'), repeat=2))
        for cell in row['cells']:
            assert cell['bindings']['learned'] == cell['meaning']
            for test in cell['tests'].values():
                assert all(test['scores'][k] == 192 for k in ('learned', 'board', 'donor'))
    assert len(seen) == 4992
    return original, seen


@lru_cache(None)
def spans(s):
    return Counter(s[i:j] for i in range(6) for j in range(i+1, 7))


def rank(paths, bits, arm):
    """Group trials by path, then compute signed squared correlations as exact fractions."""
    observed = Counter(paths)
    positive = Counter(p for p, bit in zip(paths, bits, strict=True) if bit)
    effects = defaultdict(set)
    by_path = {}
    for p in observed:
        counts = Counter()
        for sub, n in spans(p).items():
            if arm == 'Pairs' and len(sub) != 2:
                continue
            key = (len(sub), effect(sub)) if arm in ('Pooled', 'Shuffled') else sub
            effects[key].add(sub)
            counts[key] += n
        by_path[p] = counts
    size, wins = len(paths), sum(bits)
    score = {}
    for key, members in effects.items():
        label = min(members)
        sx = sum(counts[key]*observed[p] for p, counts in by_path.items())
        sxx = sum(counts[key]**2*observed[p] for p, counts in by_path.items())
        sxy = sum(counts[key]*positive[p] for p, counts in by_path.items())
        cross = size*sxy - sx*wins
        var = (size*sxx - sx**2)*wins*(size-wins)
        score[label] = Fraction(cross*abs(cross), var) if var else Fraction()
    best = max(score.values())
    tied = [k for k in score if score[k] == best]
    return (min(tied, key=lambda k: (len(k), k)), copysign(sqrt(abs(best)), best),
            len(tied), len(score))


def audit_credit(cue, trials, buttons):
    target = cue['target']
    positions = 7 - len(target)
    starts = Counter()
    hits, shuffled = cue['hits'], cue['shuffled']
    for (path, tile), i, hit in zip(trials, cue['starts'], hits, strict=True):
        assert 0 <= i < positions
        starts[path, i] += 1
        desired = path[:i] + target + path[i+len(target):]
        correct = read(move(tile, path), buttons) == read(move(tile, desired), buttons)
        assert hit == correct
        # Left and right context cancel because every operation is invertible.
        assert correct == (effect(path[i:i+len(target)]) == effect(target))
    assert len(starts) == 64*positions and set(starts.values()) == {20//positions}
    assert Counter(shuffled) == Counter(hits) == Counter({0: 960, 1: 320})
    paths = [p for p, _ in trials]
    for n in (64, 256, 640, 1280):
        for arm in ARMS:
            labels = shuffled if arm == 'Shuffled' else hits
            winner, score, ties, candidates = rank(paths[:n], labels[:n], arm)
            snap = cue['snapshots'][str(n)][arm]
            assert winner == snap['winner'], (target, n, arm, winner, snap)
            assert isclose(score, snap['score'], abs_tol=1e-11, rel_tol=0)
            assert ties == snap['ties'], (target, n, arm, ties, snap)
            assert candidates == snap['candidates']
            assert snap['windows'] == n*(5 if arm == 'Pairs' else 21)
    return cue['snapshots']['1280']


def audit_predictions(test, winner, target, tiles, buttons):
    assert test['winner'] == winner and tuple(test['grid']) == effect(winner)
    scores = Counter()
    for context in QUERIES:
        left, right = context[:-1].split('g')
        intended = left + target + right
        chosen = left + winner + right
        for tile, donor, result in zip(tiles, tiles[1:]+tiles[:1], test[context], strict=True):
            group, final, swap = result
            assert group == move(tile, left + winner)
            assert final == read(move(tile, chosen), buttons)
            assert swap == read(move(donor, chosen), buttons)
            assert final != swap
            answer = read(move(tile, intended), buttons)
            replaced = read(move(donor, intended), buttons)
            correct = effect(target) == effect(winner)
            assert (group == move(tile, left + target)) == correct
            assert (final == answer) == (swap == replaced) == correct
            scores[context] += final == answer
            scores['donor'] += swap == replaced
    return scores


def verify(tiles, balanced, out):
    if not __debug__:
        raise RuntimeError('Use Python without optimization')
    originals, seen = prerequisites(tiles, balanced)
    overall = Counter()
    decisions = []
    summary = json.loads((out/'summary.json').read_text())
    for row, frozen, report in zip(load(out), originals, summary, strict=True):
        seed, buttons, skills = row['seed'], row['buttons'], row['skills']
        assert report['seed'] == seed and report['trials'] == 1536
        assert buttons == frozen['buttons'] and skills == frozen['skills']
        assert sorted(buttons) == list(range(36))
        assert all(tuple(skills[k]) == effect(k) for k in 'AB')
        assert skills['C'] == [36+buttons.index(i) for i in range(36)]
        trials, probes, cues = row['trials'], row['tiles'], row['cues']
        counts = Counter(path for path, _ in trials)
        assert len(counts) == 64 and set(counts.values()) == {20}
        assert all(len(s) == 6 and set(s) <= set('AB') for s in counts)
        for tile in [t for _, t in trials] + probes:
            assert tile.index('2') in MARKS
            add_layout(seen, tile)
        assert Counter(x.index('2') for x in probes) == Counter({i: 8 for i in MARKS})
        assert set(cues) == set('uvwq') and {x['target'] for x in cues.values()} == TARGETS
        for tile, context in product(probes, QUERIES):
            goals = {read(move(tile, context[:-1].replace('g', t)), buttons) for t in TARGETS}
            assert len(goals) == 4
        totals = {r: Counter() for r in ALL}
        milestones = {str(n): {a: 0 for a in ARMS} for n in (64, 256, 640, 1280)}
        identified = True
        for key, cue in cues.items():
            target = cue['target']
            final = audit_credit(cue, trials, buttons)
            entry = report['by_cue'][key]
            assert entry['target'] == target and entry['positives'] == 320
            assert entry['final'] == final
            for n, counts in milestones.items():
                for arm in ARMS:
                    w = cue['snapshots'][n][arm]['winner']
                    counts[arm] += len(w) == len(target) and effect(w) == effect(target)
            winners = {a: final[a]['winner'] for a in ARMS}
            winners.update(Constant='AB', Given=target)
            for arm, winner in winners.items():
                checked = audit_predictions(cue['tests'][arm], winner, target, probes, buttons)
                for q in QUERIES:
                    assert entry['scores'][q][arm] == dict.fromkeys(('board','exact','donor'), checked[q])
                totals[arm].update(checked)
            identified &= (effect(winners['Pooled']) == effect(target)
                           and len(winners['Pooled']) == len(target)
                           and final['Pooled']['ties'] == 1)
            print(f'Seed {seed} cue {key} ({target})', winners)
        assert all(totals['Given'][q] == 768 for q in QUERIES)
        transfer = {a: r['gAC']+r['BgC'] for a, r in totals.items()}
        for a, r in totals.items():
            assert r['donor'] == sum(r[q] for q in QUERIES)
        exact = all(totals['Pooled'][q] == 768 for q in QUERIES)
        leads = transfer['Pooled'] > max(transfer[k] for k in ('Pairs','Constant','Shuffled'))
        decisions.append((identified and exact and leads, transfer['Pooled'] > transfer['Separate']))
        assert report['progression'] == milestones and report['transfer'] == transfer
        assert (report['passed'], report['pooling_lead']) == decisions[-1]
        print(f'Seed {seed} transfer /1536', transfer)
        overall.update(transfer)
    print('Total transfer /3072', dict(overall))
    print('Discovery passed', all(d[0] for d in decisions),
          'pooling advantage', all(d[1] for d in decisions))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('tiles','balanced','out'):
        parser.add_argument('--'+flag, type=Path, required=True)
    verify(**vars(parser.parse_args()))
