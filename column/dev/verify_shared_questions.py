"""Read-only C53 audit. Replay both selectors, then score and resample the pairs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean

from verify_ambiguous_context import scan
from verify_cue_reliability import HALF, PRIOR, check, predict
from verify_discover_groups import load
from verify_fresh_pairs import MODES, bootstrap, interval, rebuild, simulate
from verify_practice_selection import average, compare, csv, score, variances
from verify_split_effects import SOURCE

CONTROL = {
    'evidence.json.gz': '7fe13efc685c825deb0beb0edea611e12475191ba053757a779e19c06c132625',
    'summary.json': '7d549440f7c443ed5ea45e318f745c79205c0ab941a9abc814d75599f3bc7ec9',
}
COMMON = {'Independent': 0, 'Shared': 64, 'Hybrid': 56}
CONTRASTS = [('Hybrid', 'Independent'), ('Shared', 'Independent'), ('Hybrid', 'Shared')]


class Selector:
    """Track one private posterior by multiplying sequential predictive probabilities."""

    def __init__(self, eligible):
        self.remaining = list(eligible)
        self.votes = [[0, 0] for _ in range(5)]
        self.mass = [Fraction(1)] * 6
        self.pooled = self.evaluations = 0
        self.ids, self.scores = [], []

    def rank(self, deltas):
        # First occurrence of a difference in this order breaks ties in max().
        available = dict.fromkeys(deltas[i] for i in self.remaining)
        self.evaluations += len(available)
        return variances(available, self.mass, self.votes)

    def observe(self, index, value, observation):
        delta, cue, answer = observation
        assert answer in (0, 1)
        self.remaining.remove(index)
        self.ids.append(index)
        self.scores.append(value)
        positive = bool(answer) == (cue == 'XY')
        self.pooled += positive
        self.mass[-1] *= HALF
        for j, change in enumerate(delta):
            if change:
                counts = self.votes[j]
                k = int(positive != (change > 0))
                self.mass[j] *= Fraction(counts[k]+1, sum(counts)+2)
                counts[k] += 1
            else:
                self.mass[j] *= HALF

    def path(self, inspected, targets):
        assert len(set(self.ids)) == len(self.ids) == 64
        total = sum(self.mass)
        weights = [m/total for m in self.mass]
        fit = dict(weights=weights, votes=self.votes, pooled=self.pooled, usable=64)
        forecasts = {}
        for d in targets:
            p = predict(d, fit)
            forecasts[csv(d)] = [p['Words'], p['Fixed']]
        point = dict(inspected=inspected, evaluations=self.evaluations,
                     weights=weights, forecasts=forecasts)
        return dict(ids=self.ids, scores=self.scores, points={'64': point})


def replay(streams, deltas, pool, usable, targets):
    eligible = [i for i in pool if usable[i]]
    assert len(eligible) >= 64
    paths = {}
    for arm, common in COMMON.items():
        learners = [Selector(eligible), Selector(eligible)]
        for step in range(64):
            a, b = [s.rank(deltas) for s in learners]
            if step < common:
                assert learners[0].remaining == learners[1].remaining
                best = max(a, key=lambda d: (a[d]+b[d])/2)
                winners = [best, best]
            else:
                winners = [max(a, key=a.get), max(b, key=b.get)]
            # Commit both item IDs before decoding any feedback for this step.
            ids = [next(i for i in s.remaining if deltas[i] == d)
                   for s, d in zip(learners, winners, strict=True)]
            for s, i, values, log in zip(learners, ids, (a, b), streams, strict=True):
                s.observe(i, values[deltas[i]], log[i])
        for side, learner in zip('AB', learners, strict=True):
            paths[arm+side] = learner.path(len(pool), targets)
    assert paths['SharedA']['ids'] == paths['SharedB']['ids']
    for side in 'AB':
        for field in ('ids', 'scores'):
            assert paths['Hybrid'+side][field][:56] == paths['Shared'+side][field][:56]
    return paths


def summarize(runs, labels, test, families, held):
    """Pool disjoint test edits for error, giving each fit equal weight for costs."""
    folds = families if held else ['Full']
    result = {}
    for arm, common in COMMON.items():
        costs = []
        for run in runs:
            for key in folds:
                ids = [set(run[key][arm+side]['ids']) for side in 'AB']
                costs.append(len(ids[0] | ids[1]))
        assert 64 <= min(costs) <= max(costs) <= 128-common
        row = result[arm] = dict(distinct=average(costs))
        for side in 'AB':
            row[side] = average([score(r, arm+side, 64, held, labels, test, families)
                                 for r in runs])
    return result


def audit(pair, pool, row, report, control, baseline):
    seed = pair//16
    where = f'pair {pair}'
    items, questions, labels, test, families, groups = pool
    assert set(row) == {'pair', 'seed', 'items', 'simulated', 'runs'}, where
    assert row['pair'] == control['pair'] == pair and row['seed'] == control['seed'] == seed
    assert len(row['runs']) == len(control['runs']) == 32
    assert items == row['items'] == control['items'], where
    logs, streams = zip(*(simulate(questions, seed, 52000+2*pair+j) for j in (0, 1)))
    assert dict(zip('AB', logs, strict=True)) == row['simulated'] == control['simulated'], where
    deltas = [tuple(item['delta']) for item in items]
    usable = [item['usable'] for item in items]
    runs = []
    for i, saved in enumerate(row['runs']):
        order = list(range(429))
        Random(49000+i).shuffle(order)
        run = {}
        for key, targets in groups.items():
            allowed = [j for j in order if labels[j] != key]
            run[key] = replay(streams, deltas, allowed, usable, targets)
            for side in 'AB':
                old = control['runs'][i][key][side*2]
                own = saved[key]['Independent'+side]
                assert own['ids'] == old['ids'] and own['scores'] == old['scores']
                assert own['points']['64'] == old['points']['64']
        compare(run, saved, f'{where}/shuffle {49000+i}')
        runs.append(run)
    expected = dict(pair=pair, seed=seed)
    for mode in MODES:
        expected[mode] = summarize(runs, labels, test, families, mode == 'Held')
        for side in 'AB':
            assert report[mode]['Independent'][side] == baseline[mode]['64'][side*2], where
    compare(expected, report, where+'/summary')
    return [tuple((cue, y) for _, cue, y in stream if y is not None) for stream in streams]


def counts(values):
    return [sum(x < 0 for x in values), values.count(0), sum(x > 0 for x in values)]


def comparison(rows, left, right, draws):
    """Take differences of validated shuffle means, averaging A and B before subtraction."""
    def paired(arm):
        return (arm['A']['brier']+arm['B']['brier'])/2

    pairs = [Fraction(paired(r[left])-paired(r[right])) for r in rows]
    people = [[Fraction(r[left][s]['brier']-r[right][s]['brier']) for s in 'AB'] for r in rows]
    individuals = [x for pair in people for x in pair]
    savings = [Fraction(r[right]['distinct'])-Fraction(r[left]['distinct']) for r in rows]
    pools = [mean(pairs[:16]), mean(pairs[16:])]
    bounds = interval(pairs, draws)
    margin = Fraction(0.0005) if right == 'Independent' else Fraction(0)
    verdict = 'Inconclusive'
    if max(*pools, bounds[1]) < margin:
        verdict = 'Preserved' if margin else 'Better'
    elif min(*pools, bounds[0]) > margin:
        verdict = 'Too costly' if margin else 'Worse'
    return dict(loss=mean(pairs), pools=pools, interval=bounds, margin=margin, verdict=verdict,
                pairs=counts(pairs), individuals=counts(individuals),
                split=sum(x < 0 < y or y < 0 < x for x, y in people),
                above=sum(x > margin for x in individuals), worst=max(individuals),
                saved=mean(savings), saved_pools=[mean(savings[:16]), mean(savings[16:])])


def aggregate(reports, actual):
    draws = bootstrap()
    assert set(actual) == set(MODES)
    for mode in MODES:
        rows = [r[mode] for r in reports]
        arms = {}
        for arm in COMMON:
            learners = [r[arm][s] for r in rows for s in 'AB']
            arms[arm] = {k: mean(Fraction(p[k]) for p in learners)
                         for k in learners[0] if k != 'by_family'}
            arms[arm]['distinct'] = mean(Fraction(r[arm]['distinct']) for r in rows)
        comparisons = {l+'-'+r: comparison(rows, l, r, draws) for l, r in CONTRASTS}
        check(dict(arms=arms, comparisons=comparisons), actual[mode], mode+'/aggregate')
        for name, result in comparisons.items():
            print(mode, name, json.dumps(result, default=float),
                  'saving in both pools', min(result['saved_pools']) > 0)


def tail_diagnostics(rows):
    """How often do the eight private choices actually change the evidence?"""
    for mode in MODES:
        fits = [g for r in rows for run in r['runs'] for k, g in run.items()
                if (k == 'Full') == (mode == 'Full')]
        changed = []
        for g in fits:
            shared = set(g['SharedA']['ids'])
            tails = [set(g['Hybrid'+s]['ids']) for s in 'AB']
            changed.append([len(ids - shared) for ids in tails])
        flat = [n for pair in changed for n in pair]
        print(mode, 'private tail compared to Shared', len(fits), 'fits,',
              sum(a == b == 0 for a, b in changed), 'unchanged for both,',
              sum(bool(a) != bool(b) for a, b in changed), 'changed for just one,',
              sum(a > 0 and b > 0 for a, b in changed), 'changed for both,',
              mean(flat), 'mean replaced IDs per learner')


def verify(source, prior, control, out, workers):
    if not __debug__:
        raise RuntimeError('Enable assertions for verification')
    for path, digest in [(source/'evidence.json', SOURCE), (prior/'evidence.json', PRIOR),
                         *((control/k, v) for k, v in CONTROL.items())]:
        assert sha256(path.read_bytes()).hexdigest() == digest, path
    manifest = out/'SHA256SUMS'
    if manifest.exists():
        names = {'evidence.json.gz', 'summary.json', 'aggregate.json', 'comparison.html'}
        for line in manifest.read_text().splitlines():
            digest, name = line.split()
            names.remove(name)
            assert sha256((out/name).read_bytes()).hexdigest() == digest, name
        assert not names, names
    strings, _ = scan()
    pools = [rebuild(old, log, strings) for old, log in zip(load(source), load(prior), strict=True)]
    with gzip.open(control/'evidence.json.gz', 'rt') as f:
        controls = json.load(f)
    with gzip.open(out/'evidence.json.gz', 'rt') as f:
        rows = json.load(f)
    reports = json.loads((out/'summary.json').read_text())
    baselines = json.loads((control/'summary.json').read_text())
    assert len(rows) == len(controls) == len(reports) == len(baselines) == 32
    answers = set()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        assignments = [pools[i//16] for i in range(32)]
        decoded = executor.map(audit, range(32), assignments, rows, reports, controls, baselines)
        for pair, streams in enumerate(decoded):
            answers.update(streams)
            assert len(answers) == 2*(pair+1), 'Repeated usable answer stream'
            print('Verified pair', pair, 'pool', pair//16, flush=True)
    print('Verified 64 streams and 8192 comparisons of three selectors, including C52 controls')
    aggregate(reports, json.loads((out/'aggregate.json').read_text()))
    tail_diagnostics(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'prior', 'control', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--workers', type=int, default=16)
    verify(**vars(parser.parse_args()))
