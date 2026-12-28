"""C47. Two legal parses, equal prior odds and a noisy preceding cue."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import product
import json
from math import prod
from pathlib import Path
from random import Random

from count_parser import DRAW
from discover_groups import compile_links
from group_boundaries import cuts, expand
from matched_moves import CHECKPOINT, inputs, positions
from piece_parser import CODES, PIECES
from split_effects import decisions, write

WORDS = ('AB', 'BA', 'AAA', 'AAB', 'BAB')
TOKENS = tuple(CODES[s] for s in WORDS)
BAB = CODES['BAB']
ORDERS = ('XY', 'YX')
ARMS = ('Context', 'Hidden', 'Independent', 'Swapped', 'Mean', 'Best', 'Ceiling')


def lengths(path):
    return tuple(len(PIECES[k]) for k in path)


def generate():
    """Simulator only. Enumerate every possible generator history."""
    histories = defaultdict(list)
    for n in (5, 6, 7):
        for letters in product(TOKENS, repeat=n):
            path = ''.join(letters)
            raw = expand(path, PIECES)
            if len(raw) in (14, 15):
                histories[raw].append(path)
    return histories


def readings(raw):
    """Selector input is raw moves. Search the supplied dictionary by prefix."""
    def visit(i, prefix):
        if i == len(raw):
            if 5 <= len(prefix) <= 7:
                yield prefix
            return
        for word, token in zip(WORDS, TOKENS, strict=True):
            if raw.startswith(word, i):
                yield from visit(i+len(word), prefix+token)
    return sorted(visit(0, ''), key=lengths)


def setup(old):
    @lru_cache(maxsize=16384)
    def transform(path):
        return compile_links(old['skills'], path)

    for k, text in PIECES.items():
        assert transform(k) == transform(text)
    cues = {}
    for name, c in old['cues'].items():
        winner = c['snapshots'][CHECKPOINT]['Infer']['winner']
        assert transform(winner) == transform(c['target'])
        cues[name] = dict(width=c['width'], target=c['target'], winner=winner)
    return transform, cues


def edit(path, cue, start, transform, *, learner=False):
    end = start + cue['width']
    if end > len(path):
        return None
    insert = cue['winner' if learner else 'target']
    return transform(path[:start]+insert+path[end:])


def classify(paths, cues, transform):
    left, right = paths
    assert transform(left) == transform(right) == transform(expand(left, PIECES))
    offsets = [cuts(p, PIECES) for p in paths]
    kinds = []
    for cue, start in positions(cues, min(map(len, paths))):
        end = start+cue['width']
        x, y = (edit(p, cue, start, transform) for p in paths)
        if len({(v[start], v[end]) for v in offsets}) == 1:
            assert x == y
            kinds.append('S')
        else:
            kinds.append('E' if x == y else 'D')
    return ''.join(kinds)


def informative(paths):
    return paths[0].count(BAB) != paths[1].count(BAB)


def census(histories, cues, transform):
    """Pair the histories before consulting any learner preferences."""
    counts, records = {}, []
    for n in (14, 15):
        sizes = Counter(len(v) for raw, v in histories.items() if len(raw) == n)
        counts[str(n)] = dict(multiplicity={str(k): sizes[k] for k in sorted(sizes)},
                              pairs=0, requests=0, S=0, E=0, D=0, informative=0)
    for raw, origins in sorted(histories.items()):
        if len(origins) != 2:
            continue
        paths = readings(raw)
        assert paths == sorted(origins, key=lengths) and paths[0] != paths[1]
        kinds = classify(paths, cues, transform)
        records.append(dict(raw=raw, paths=paths, kinds=kinds, train=None, choices=None))
        stats = counts[str(len(raw))]
        stats['pairs'] += 1
        stats['requests'] += len(kinds)
        for code in 'SED':
            stats[code] += kinds.count(code)
        if informative(paths):
            stats['informative'] += kinds.count('D')
    for length, s in counts.items():
        print('Length', length, json.dumps(s), 'raw-only maximum',
              s['requests']*2-s['D'], '/', s['requests']*2, flush=True)
    return records, counts


def preferred(paths, seed):
    """Simulator-only convention. Return the reading favored by XY, if any."""
    if not informative(paths):
        return None
    return int(paths[1].count(BAB) > paths[0].count(BAB)) ^ seed


def pulse(favored, truth, draw):
    threshold = 2 if favored is None else (3 if truth == favored else 1)
    return 'XY' if draw < threshold else 'YX'


def vector(path):
    return tuple(path.count(k) for k in TOKENS)


def reinforce(weights, order, chosen, other, hit):
    """Use the single observed bit, even when both alternatives would work."""
    row = weights[order]
    for j, (a, b) in enumerate(zip(vector(chosen), vector(other), strict=True)):
        row[j] += (1 if hit else -1)*(a-b)


def fit(records, seed, cues, transform):
    weights = {order: [0]*len(TOKENS) for order in ORDERS}
    rng = Random(4710+seed)
    for r in records:
        if len(r['raw']) != 14:
            continue
        paths = readings(r['raw'])
        truth, draw = rng.randrange(2), rng.randrange(4)
        order = pulse(preferred(r['paths'], seed), truth, draw)
        # Reserve independent random draws. Only reveal the address after choice.
        index = rng.randrange(len(r['kinds']))
        chosen = rng.randrange(2)
        cue, start = list(positions(cues, min(map(len, paths))))[index]
        result = edit(paths[chosen], cue, start, transform, learner=True)
        expected = edit(r['paths'][truth], cue, start, transform)
        hit = int(result == expected)
        reinforce(weights, order, paths[chosen], paths[1-chosen], hit)
        r['train'] = dict(truth=truth, draw=draw, cue=order, request=index, chosen=chosen, hit=hit)
    return weights


def spellings(weights):
    totals = {n: sum(weights[k] for k, v in PIECES.items() if len(v) == n) for n in (2, 3)}
    return {k: Fraction(weights[k], totals[len(v)]) for k, v in PIECES.items()}


def select(paths, row, probabilities):
    """Commit before the edit. Canonical tie breaking never uses presentation order."""
    def rank(p):
        score = sum(a*b for a, b in zip(row, vector(p), strict=True))
        return -score, -prod(probabilities[t] for t in p), lengths(p)
    return min(paths, key=rank)


def predict(raw, weights, frozen, draws):
    paths = readings(raw)
    probabilities = spellings(frozen)
    hidden = [a+b for a, b in zip(weights['XY'], weights['YX'], strict=True)]
    choices = {}
    for name, row in {**weights, 'Hidden': hidden}.items():
        choices[name] = select(paths, row, probabilities)
        assert choices[name] == select(paths[::-1], row, probabilities)
    for arm, decision in decisions(raw, frozen, draws).items():
        choices[arm] = decision['path']
    return choices


def scenarios(record, seed):
    """Evaluator only. Integrate over the two hidden histories and four cue draws."""
    proposals = record['choices']
    paths = record['paths']
    favored = preferred(paths, seed)
    for truth, draw in product(range(2), range(4)):
        order = pulse(favored, truth, draw)
        oracle = 0 if favored is None else favored ^ int(order == 'YX')
        yield truth, dict(Context=proposals[order], Swapped=proposals[order[::-1]],
                          Independent=proposals[ORDERS[draw//2]], Hidden=proposals['Hidden'],
                          Mean=proposals['Mean'], Best=proposals['Best'], Ceiling=paths[oracle])


def tally(r, seed, cues, transform):
    paths, kinds = r['paths'], r['kinds']
    requests = list(positions(cues, min(map(len, paths))))
    assert len(requests) == len(kinds)
    truth_maps = [[edit(p, c, i, transform) for c, i in requests] for p in paths]
    assert all((x == y) == (k != 'D') for x, y, k in zip(*truth_maps, kinds, strict=True))
    results = {}
    for path in set(paths) | set(r['choices'].values()):
        assert expand(path, PIECES) == r['raw'] and transform(path) == transform(r['raw'])
        predicted = [edit(path, c, i, transform, learner=True) for c, i in requests]
        for label, target in enumerate(truth_maps):
            hits = Counter('conflict' if code == 'D' else 'same'
                           for code, x, y in zip(kinds, predicted, target, strict=True) if x == y)
            hits['exact'] = int(paths[label] == path)
            results[label, path] = hits
    stats = {a: Counter(same=0, conflict=0, exact=0) for a in ARMS}
    for label, choices in scenarios(r, seed):
        for arm, path in choices.items():
            stats[arm].update(results[label, path])
    for counts in stats.values():
        assert all(counts[k] <= stats['Ceiling'][k] for k in counts)
    return stats


def summarize(records, seed, cues, transform):
    scores = {}
    for pool in ('All', 'New', 'Old'):
        scores[pool] = dict(strings=0, requests=0, S=0, E=0, D=0, informative=0,
                            arms={a: Counter(same=0, conflict=0, exact=0) for a in ARMS})
    for r in records:
        if len(r['raw']) != 15:
            continue
        stats = tally(r, seed, cues, transform)
        pool = 'New' if all(BAB in path for path in r['paths']) else 'Old'
        for group in ('All', pool):
            s = scores[group]
            s['strings'] += 1
            s['requests'] += len(r['kinds'])
            for code in 'SED':
                s[code] += r['kinds'].count(code)
            if informative(r['paths']):
                s['informative'] += r['kinds'].count('D')
            for arm, result in stats.items():
                s['arms'][arm].update(result)
    for name, s in scores.items():
        print(seed, name, json.dumps(s))
        assert s['arms']['Ceiling']['conflict'] == 4*s['D']+2*s['informative']
        for arm in ('Independent', 'Hidden'):
            assert s['arms'][arm]['conflict'] == 4*s['D']
    return scores


def evaluate(old, transform, cues, records, counts):
    seed = old['seed']
    weights = fit(records, seed, cues, transform)
    print('Seed', seed, 'rows', weights)
    snapshot = {k: tuple(v) for k, v in weights.items()}
    rng = Random(4700+seed)
    frozen = old['parses']['Infer']['weights'][CHECKPOINT]
    for r in records:
        if len(r['raw']) == 15:
            r['choices'] = predict(r['raw'], weights, frozen, (rng.randrange(DRAW), rng.randrange(DRAW)))
    assert snapshot == {k: tuple(v) for k, v in weights.items()}
    scores = summarize(records, seed, cues, transform)
    return (dict(seed=seed, cues=cues, weights=weights, records=records),
            dict(seed=seed, census=counts, scores=scores))


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--census', action='store_true')
    group.add_argument('--out', type=Path)
    args = parser.parse_args()
    originals = inputs(args.source)
    histories = generate()
    jobs = []
    for old in originals:
        transform, cues = setup(old)
        print('Seed', old['seed'])
        records, counts = census(histories, cues, transform)
        jobs.append((old, transform, cues, records, counts))
    assert jobs[0][-1] == jobs[1][-1]
    if args.out:
        results = [evaluate(*job) for job in jobs]
        assert originals == inputs(args.source)
        write(results, args.out)


if __name__ == '__main__':
    main()
