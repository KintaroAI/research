"""C49. Choose queries by disagreement between C48's explanations."""
import argparse
from collections import Counter, defaultdict, deque
from fractions import Fraction
from pathlib import Path
from random import Random
from statistics import mean

from ambiguous_context import edit, positions, readings, setup
from cue_reliability import (HALF, difference, family, feedback, fit, forecast,
                             metrics, sources, truth, write)

BUDGETS = (8, 16, 32, 64)
POLICIES = ('Random', 'Disagreement')
ORDERS = 32


def inspect(raw, address, cues, transform):
    """The edit address is visible, but its outcome is hidden."""
    paths = readings(raw)
    assert len(paths) == 2
    cue, start = list(positions(cues, min(map(len, paths))))[address]
    boards = [edit(path, cue, start, transform, learner=True) for path in paths]
    assert None not in boards
    return dict(raw=raw, delta=difference(paths), usable=boards[0] != boards[1])


def prepare(old, prior):
    transform, cues = setup(old)
    assert cues == prior['cues'] and prior['seed'] == old['seed']
    log = [r for r in prior['records'] if len(r['raw']) == 14]
    items = [inspect(r['raw'], r['train']['request'], cues, transform) for r in log]

    def reveal(i):
        assert items[i]['usable']
        t = log[i]['train']
        obs = feedback(log[i]['raw'], t['cue'], t['chosen'], t['request'], t['hit'],
                       cues, transform)
        assert obs.delta == items[i]['delta'] and obs.vote in (0, 1)
        return obs

    test = [r['raw'] for r in prior['records'] if len(r['raw']) == 15]
    assert len(items) == 429 and len(set(test)) == len(test) == 839
    deltas = sorted({difference(readings(raw)) for raw in test})
    groups = {'Full': deltas}
    for key in sorted(set(map(family, deltas))):
        groups[key] = [d for d in deltas if family(d) == key]
    assert len(groups) == 8
    return items, reveal, groups


def coverage(items, groups):
    for key in groups:
        pool = [r for r in items if family(r['delta']) != key]
        usable = [r for r in pool if r['usable']]
        print(key, 'items', len(pool), 'usable', len(usable),
              'distinct differences', len({r['delta'] for r in usable}), flush=True)
        assert len(usable) >= max(BUDGETS)


def disagreement(delta, model):
    """Posterior variance across conditional means, using exact tie comparisons."""
    probs = [HALF if not x else Fraction(1+(a if x > 0 else b), 2+a+b)
             for x, (a, b) in zip(delta, model['votes'], strict=True)] + [HALF]
    weighted = list(zip(model['weights'], probs, strict=True))
    return sum(w*p*p for w, p in weighted) - sum(w*p for w, p in weighted)**2


def snapshot(observations, targets, inspected, evaluations):
    model = fit(observations)
    forecasts = {}
    for d in targets:
        prediction = forecast(d, model)
        forecasts[','.join(map(str, d))] = [prediction['Words'], prediction['Fixed']]
    return dict(inspected=inspected, evaluations=evaluations,
                weights=model['weights'], forecasts=forecasts)


def query(items, reveal, order, targets, policy, budgets=BUDGETS):
    """Random scans lazily. Disagreement indexes each usable signed difference once."""
    assert policy in POLICIES
    groups = defaultdict(deque)
    if policy == 'Disagreement':
        for rank, i in enumerate(order):
            item = items[i]
            if item['usable']:
                groups[item['delta']].append((rank, i))
    ids, observations, scores, points = [], [], [], {}
    inspected = evaluations = 0
    for step in range(1, max(budgets)+1):
        if policy == 'Random':
            while True:
                i = order[inspected]
                inspected += 1
                if items[i]['usable']:
                    break
        else:
            inspected = len(order)
            model = fit(observations)
            ranks = {d: disagreement(d, model) for d in groups}
            evaluations += len(ranks)
            winner = max(groups, key=lambda d: (ranks[d], -groups[d][0][0]))
            scores.append(ranks[winner])
            _, i = groups[winner].popleft()
            if not groups[winner]:
                del groups[winner]
        ids.append(i)
        observations.append(reveal(i))
        if step in budgets:
            points[str(step)] = snapshot(observations, targets, inspected, evaluations)
    assert len(set(ids)) == len(ids)
    return dict(ids=ids, scores=scores, points=points)


def practice(items, reveal, groups, shuffle):
    permutation = list(range(len(items)))
    Random(49000 + shuffle).shuffle(permutation)
    runs = {}
    for key, targets in groups.items():
        order = [i for i in permutation if family(items[i]['delta']) != key]
        pair = {arm: query(items, reveal, order, targets, arm) for arm in POLICIES}
        assert pair['Random']['ids'][0] == pair['Disagreement']['ids'][0]
        runs[key] = pair
    return runs


def test_counts(prior):
    """Only the evaluator reads edit labels and the simulator's association."""
    counts = Counter()
    same = 0
    for r in prior['records']:
        if len(r['raw']) == 15:
            paths = readings(r['raw'])
            assert r['paths'] == paths and r['train'] is None
            d = difference(paths)
            conflicts = r['kinds'].count('D')
            same += len(r['kinds']) - conflicts
            counts[d, truth(paths, prior['seed'])] += conflicts
    assert same == 9404 and sum(counts.values()) == 12685
    assert sum(n for (_, q), n in counts.items() if q == HALF) == 3509
    return counts


def measure(items, run, counts, mode, policy, budget):
    """A held score combines disjoint test cases from seven separate fits."""
    fits, queried = {}, {}
    for key, pair in run.items():
        if (key == 'Full') == (mode == 'Full'):
            fits[key] = pair[policy]['points'][str(budget)]
            queried[key] = {family(items[i]['delta']) for i in pair[policy]['ids'][:budget]}
            assert key not in queried[key]
    totals, errors, sizes = Counter(), Counter(), Counter()
    seen = {}
    for (d, q), n in counts.items():
        group = family(d)
        key = 'Full' if mode == 'Full' else group
        p, fixed = fits[key]['forecasts'][','.join(map(str, d))]
        m = metrics(p, q)
        seen[group] = int(group in queried[key])
        sizes[group] += n
        errors[group] += n*m['brier']
        totals['fixed'] += n*metrics(fixed, q)['brier']
        totals['unqueried'] += n*(1-seen[group])
        if q == HALF:
            totals['neutral'] += n*m['brier']
            totals['confidence'] += n*m['confidence']
        else:
            totals['informative'] += n*m['brier']
            totals['favored'] += n*m['favored']
    return dict(brier=sum(errors.values())/12685, fixed=totals['fixed']/12685,
                informative=totals['informative']/9176, favored=totals['favored']/9176,
                neutral=totals['neutral']/3509, confidence=totals['confidence']/3509,
                mass=mean(f['weights'][4] for f in fits.values()),
                inspected=Fraction(sum(f['inspected'] for f in fits.values()), len(fits)),
                evaluations=Fraction(sum(f['evaluations'] for f in fits.values()), len(fits)),
                families=Fraction(sum(map(len, queried.values())), len(fits)),
                unqueried=Fraction(totals['unqueried'], 12685),
                by_family={k: dict(brier=errors[k]/sizes[k], queried=seen[k]) for k in sorted(sizes)})


def average(rows):
    if isinstance(rows[0], dict):
        return {k: average([r[k] for r in rows]) for k in rows[0]}
    return float(mean(rows))


def summarize(items, runs, counts, mode, budget):
    scores = {a: [measure(items, run, counts, mode, a, budget) for run in runs]
              for a in POLICIES}
    gaps = [r['brier']-d['brier'] for r, d in zip(*scores.values(), strict=True)]
    return dict(Random=average(scores['Random']), Disagreement=average(scores['Disagreement']),
                wins=sum(g > 0 for g in gaps), ties=gaps.count(0), losses=sum(g < 0 for g in gaps))


def evaluate(items, reveal, groups, prior):
    seed = prior['seed']
    runs = [practice(items, reveal, groups, i) for i in range(ORDERS)]
    counts = test_counts(prior)
    summary = dict(seed=seed)
    for mode in ('Full', 'Held'):
        summary[mode] = {}
        for budget in BUDGETS:
            s = summarize(items, runs, counts, mode, budget)
            summary[mode][str(budget)] = s
            print(seed, mode, budget, 'wins, ties, losses', s['wins'], s['ties'], s['losses'])
            for a in POLICIES:
                print(a, {k: round(v, 7) for k, v in s[a].items() if k != 'by_family'}, flush=True)
    # Serialize only after exact paired comparisons.
    for run in runs:
        for pair in run.values():
            for t in pair.values():
                t['scores'] = list(map(float, t['scores']))
                for point in t['points'].values():
                    point['weights'] = list(map(float, point['weights']))
                    for k, probs in point['forecasts'].items():
                        point['forecasts'][k] = list(map(float, probs))
    return dict(seed=seed, items=items, runs=runs), summary


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--prior', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--coverage', action='store_true')
    mode.add_argument('--out', type=Path)
    args = parser.parse_args()
    rows = sources(args.source, args.prior)
    jobs = []
    for old, prior in rows:
        print('Seed', old['seed'])
        items, reveal, groups = prepare(old, prior)
        coverage(items, groups)
        jobs.append((items, reveal, groups, prior))
    if args.out:
        results = [evaluate(*job) for job in jobs]
        assert sources(args.source, args.prior) == rows
        write(results, args.out)


if __name__ == '__main__':
    main()
