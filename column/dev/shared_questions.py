"""C53. Joint question selection with private feedback and an optional private tail."""
import argparse
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import file_digest
import json
from pathlib import Path
from random import Random
from statistics import mean

from borrowed_curiosity import second_stream
from cue_reliability import family, fit, sources
from fresh_pairs import MODES, PER_POOL, resamples, streams
from practice_selection import (ORDERS, average, coverage, disagreement, measure,
                                prepare, snapshot, test_counts)

ARMS = ('Independent', 'Shared', 'Hybrid')
CONTRASTS = (('Hybrid', 'Independent'), ('Shared', 'Independent'), ('Hybrid', 'Shared'))
BUDGET = 64
PREFIX = 56
MARGIN = 0.0005
CONTROL = {'evidence.json.gz': '7fe13efc685c825deb0beb0edea611e12475191ba053757a779e19c06c132625',
           'summary.json': '7d549440f7c443ed5ea45e318f745c79205c0ab941a9abc814d75599f3bc7ec9'}


def candidates(items, order):
    """Group by the signed count differences used by C49's selector."""
    groups = defaultdict(deque)
    for rank, i in enumerate(order):
        if items[i]['usable']:
            groups[items[i]['delta']].append((rank, i))
    return dict(groups)


def choose(ranks, available, shared):
    """The coordinator sees both sets of scores before either learner receives feedback."""
    def best(scores, groups):
        return max(groups, key=lambda d: (scores[d], -groups[d][0][0]))

    if shared:
        assert available[0] == available[1]
        joint = {d: (ranks[0][d] + ranks[1][d])/2 for d in available[0]}
        winner = best(joint, available[0])
        return winner, winner
    return tuple(best(s, g) for s, g in zip(ranks, available, strict=True))


def select(items, callbacks, order, targets, prefix, budget=BUDGET):
    """Select a pair of lists. No test outcomes or partner observations enter a fit."""
    if not 0 <= prefix <= budget:
        raise ValueError('Invalid shared prefix')
    available = [candidates(items, order) for _ in callbacks]
    observations = [[], []]
    paths = [dict(ids=[], scores=[]) for _ in callbacks]
    evaluations = [0, 0]
    for step in range(budget):
        ranks = []
        for j in range(2):
            model = fit(observations[j])
            ranks.append({d: disagreement(d, model) for d in available[j]})
            evaluations[j] += len(available[j])
        winners = choose(ranks, available, step < prefix)
        for j, d in enumerate(winners):
            queue = available[j][d]
            _, i = queue.popleft()
            if not queue:
                del available[j][d]
            paths[j]['ids'].append(i)
            paths[j]['scores'].append(ranks[j][d])
        for j, reveal in enumerate(callbacks):
            obs = reveal(paths[j]['ids'][-1])
            assert obs.delta == winners[j] and obs.vote in (0, 1)
            observations[j].append(obs)
    for j, path in enumerate(paths):
        assert len(set(path['ids'])) == budget
        point = snapshot(observations[j], targets, len(order), evaluations[j])
        path['points'] = {str(budget): point}
    assert paths[0]['ids'][:prefix] == paths[1]['ids'][:prefix]
    return paths


def practice(items, callbacks, groups, shuffle):
    order = list(range(len(items)))
    Random(49000+shuffle).shuffle(order)
    result = {}
    for key, targets in groups.items():
        pool = [i for i in order if family(items[i]['delta']) != key]
        paths = result[key] = {}
        for arm, prefix in zip(ARMS, (0, BUDGET, PREFIX), strict=True):
            a, b = select(items, callbacks, pool, targets, prefix)
            paths[arm+'A'], paths[arm+'B'] = a, b
        for who in 'AB':
            for field in ('ids', 'scores'):
                assert paths['Hybrid'+who][field][:PREFIX] == paths['Shared'+who][field][:PREFIX]
    return result


def summarize(items, runs, counts, mode, arm):
    rows = {who: average([measure(items, r, counts, mode, arm+who, BUDGET)
                          for r in runs]) for who in 'AB'}
    sizes = [len(set(g[arm+'A']['ids']) | set(g[arm+'B']['ids']))
             for r in runs for k, g in r.items() if (k == 'Full') == (mode == 'Full')]
    assert len(sizes) == ORDERS*(1 if mode == 'Full' else 7)
    assert min(sizes) >= BUDGET and max(sizes) <= {'Independent': 128, 'Shared': 64,
                                                   'Hybrid': 72}[arm]
    return dict(**rows, distinct=mean(sizes))


def replicate(job):
    pair, items, groups, old, prior = job
    assert pair//PER_POOL == old['seed'] == prior['seed']
    (log_a, a), (log_b, b) = [second_stream(items, old, prior, draw_seed=s) for s in streams(pair)]
    runs = [practice(items, (a, b), groups, i) for i in range(ORDERS)]
    counts = test_counts(prior)
    summary = dict(pair=pair, seed=old['seed'])
    for mode in MODES:
        summary[mode] = {arm: summarize(items, runs, counts, mode, arm) for arm in ARMS}
    evidence = dict(pair=pair, seed=old['seed'], items=items, runs=runs,
                    simulated=dict(A=log_a, B=log_b))
    return json.dumps(evidence, separators=(',', ':'), default=float).encode(), summary


def verdict(pools, interval, margin):
    checks = pools + interval
    if max(checks) < margin:
        return 'Preserved' if margin else 'Better'
    if min(checks) > margin:
        return 'Too costly' if margin else 'Worse'
    return 'Inconclusive'


def contrast(rows, left, right, draws):
    def pair(path):
        return (path['A']['brier'] + path['B']['brier'])/2

    def counts(xs):
        return [sum(x < 0 for x in xs), xs.count(0), sum(x > 0 for x in xs)]

    def by_pool(xs):
        return [mean(xs[:PER_POOL]), mean(xs[PER_POOL:])]

    losses = [pair(r[left]) - pair(r[right]) for r in rows]
    people = [[r[left][j]['brier'] - r[right][j]['brier'] for j in 'AB'] for r in rows]
    individuals = [x for p in people for x in p]
    savings = [r[right]['distinct'] - r[left]['distinct'] for r in rows]
    pools = by_pool(losses)
    boot = sorted(sum(losses[i] for i in draw)/len(draw) for draw in draws)
    interval = [boot[499], boot[19499]]
    margin = MARGIN if right == 'Independent' else 0.0
    return dict(loss=mean(losses), pools=pools, interval=interval, margin=margin,
                verdict=verdict(pools, interval, margin), pairs=counts(losses),
                individuals=counts(individuals), split=sum(x*y < 0 for x, y in people),
                above=sum(x > margin for x in individuals), worst=max(individuals),
                saved=mean(savings), saved_pools=by_pool(savings))


def aggregate(summaries):
    assert len(summaries) == 2*PER_POOL
    assert all((r['pair'], r['seed']) == (i, i//PER_POOL) for i, r in enumerate(summaries))
    draws = resamples()
    results = {}
    for mode in MODES:
        rows = [s[mode] for s in summaries]
        arms = {}
        for arm in ARMS:
            metrics = average([r[arm][j] for r in rows for j in 'AB'])
            del metrics['by_family']
            arms[arm] = dict(**metrics, distinct=mean(r[arm]['distinct'] for r in rows))
        comparisons = {a+'-'+b: contrast(rows, a, b, draws) for a, b in CONTRASTS}
        results[mode] = dict(arms=arms, comparisons=comparisons)
    return results


def control_files(control):
    for name, digest in CONTROL.items():
        with (control/name).open('rb') as f:
            if file_digest(f, 'sha256').hexdigest() != digest:
                raise ValueError(f'Expected C52 {name}')


def check_control(control, traces, summaries):
    """C52 is comparison evidence only. Read its paths after all predictions freeze."""
    control_files(control)
    reports = json.loads((control/'summary.json').read_bytes())
    with gzip.open(control/'evidence.json.gz', 'rt') as f:
        logged = json.load(f)
    for trace, row, old, report in zip(traces, summaries, logged, reports, strict=True):
        new = json.loads(trace)
        assert all(old[k] == new[k] for k in ('pair', 'seed', 'items', 'simulated'))
        for r, s in zip(new['runs'], old['runs'], strict=True):
            assert r.keys() == s.keys()
            for key in s:
                for j in 'AB':
                    actual, expected = r[key]['Independent'+j], s[key][j+j]
                    for field in ('ids', 'scores'):
                        assert actual[field] == expected[field]
                    assert actual['points']['64'] == expected['points']['64']
        for mode in MODES:
            for j in 'AB':
                assert row[mode]['Independent'][j] == report[mode]['64'][j+j]
    print('C52 exact match for inputs, 16384 independent paths, final forecasts and summaries')


def run(jobs, control, out, workers):
    if out.exists():
        raise FileExistsError(out)
    traces, summaries = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for trace, row in pool.map(replicate, jobs):
            traces.append(trace)
            summaries.append(row)
            print('Pair', row['pair'], 'pool', row['seed'], 'ready', flush=True)
    check_control(control, traces, summaries)
    results = aggregate(summaries)
    print(json.dumps(results, indent=2), flush=True)
    out.mkdir(parents=True, exist_ok=False)
    payload = b'['+b','.join(traces)+b']\n'
    (out/'evidence.json.gz').write_bytes(gzip.compress(payload, compresslevel=3, mtime=0))
    for name, data in [('summary', summaries), ('aggregate', results)]:
        (out/(name+'.json')).write_text(json.dumps(data, indent=2)+'\n')


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser()
    for key in ('source', 'prior', 'control'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--workers', type=int, default=16)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--coverage', action='store_true')
    mode.add_argument('--out', type=Path)
    args = parser.parse_args()
    rows = sources(args.source, args.prior)
    control_files(args.control)
    jobs = []
    for old, prior in rows:
        print('Pool', old['seed'])
        items, _, groups = prepare(old, prior)
        coverage(items, groups)
        for _ in range(PER_POOL):
            jobs.append((len(jobs), items, groups, old, prior))
    if args.out:
        run(jobs, args.control, args.out, args.workers)
        assert sources(args.source, args.prior) == rows


if __name__ == '__main__':
    main()
