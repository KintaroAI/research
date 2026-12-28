"""C52. Replicate the reciprocal question swap on independent pairs of outcomes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from random import Random
from statistics import mean, median

from borrowed_curiosity import practice, second_stream, summarize
from cue_reliability import sources
from practice_selection import BUDGETS, ORDERS, coverage, prepare, test_counts

PER_POOL = 16
MODES = ('Full', 'Held')


def streams(pair):
    if not 0 <= pair < 2*PER_POOL:
        raise ValueError('Pair index outside the planned sample')
    return 52000+2*pair, 52001+2*pair


def resamples():
    """Stratified bootstrap of pairs. Reuse these indices at every checkpoint."""
    rng = Random(52999)
    return [tuple(offset+rng.randrange(PER_POOL)
                  for offset in (0, PER_POOL) for _ in range(PER_POOL)) for _ in range(20000)]


def record(gains):
    return [sum(x > 0 for x in gains), gains.count(0), sum(x < 0 for x in gains)]


def describe(rows, draws):
    """Each row is a full pair after averaging over the 32 within-pair shuffles."""
    assert len(rows) == 2*PER_POOL

    def gain(comparison):
        return comparison['borrowed'] - comparison['own']

    pairs = [r['comparisons']['Both'] for r in rows]
    gains = list(map(gain, pairs))
    people = [(gain(r['comparisons']['A']), gain(r['comparisons']['B'])) for r in rows]
    boot = sorted(sum(gains[i] for i in sample)/len(sample) for sample in draws)
    return dict(own=mean(p['own'] for p in pairs), borrowed=mean(p['borrowed'] for p in pairs),
                gain=mean(gains), median=median(gains),
                pools=[mean(gains[:PER_POOL]), mean(gains[PER_POOL:])],
                interval=[boot[499], boot[19499]], pairs=record(gains),
                individuals=record([v for pair in people for v in pair]),
                split=sum(x*y < 0 for x, y in people), overlap=mean(r['overlap'] for r in rows))


def aggregate(summaries):
    assert len(summaries) == 2*PER_POOL
    assert all((r['pair'], r['seed']) == (i, i//PER_POOL) for i, r in enumerate(summaries))
    draws = resamples()
    return {mode: {str(n): describe([r[mode][str(n)] for r in summaries], draws)
                   for n in BUDGETS} for mode in MODES}


def decision(results):
    checks = [v for b in ('32', '64') for v in results[b]['pools'] + results[b]['interval']]
    if min(checks) > 0:
        return 'Own'
    if max(checks) < 0:
        return 'Borrowed'
    return 'Inconclusive'


def replicate(job):
    pair, items, groups, old, prior = job
    seed_a, seed_b = streams(pair)
    assert pair//PER_POOL == old['seed'] == prior['seed']
    log_a, a = second_stream(items, old, prior, draw_seed=seed_a)
    log_b, b = second_stream(items, old, prior, draw_seed=seed_b)
    assert log_a != log_b
    runs = [practice(items, a, b, groups, i) for i in range(ORDERS)]
    counts = test_counts(prior)
    summary = dict(pair=pair, seed=old['seed'])
    for mode in MODES:
        summary[mode] = {str(n): summarize(items, runs, counts, mode, n) for n in BUDGETS}
    evidence = dict(pair=pair, seed=old['seed'], items=items, runs=runs,
                    simulated=dict(A=log_a, B=log_b))
    # Keep the archive exact up to C51's final serialization, with no fit shared across jobs.
    return json.dumps(evidence, separators=(',', ':'), default=float).encode(), summary


def run(jobs, out, workers):
    if out.exists():
        raise FileExistsError(out)
    traces, summaries, seen = [], [], set()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for trace, report in pool.map(replicate, jobs):
            for stream in json.loads(trace)['simulated'].values():
                key = tuple((r['cue'], r['chosen'], r['hit']) for r in stream)
                if key in seen:
                    raise ValueError('Repeated answer stream')
                seen.add(key)
            traces.append(trace)
            summaries.append(report)
            print('Pair', report['pair'], 'pool', report['seed'], 'Full 64',
                  report['Full']['64']['comparisons']['Both'], flush=True)
    assert len(seen) == 4*PER_POOL
    results = aggregate(summaries)
    for mode in MODES:
        for budget, row in results[mode].items():
            print(mode, budget, json.dumps(row))
        print(mode, 'planned decision', decision(results[mode]))
    out.mkdir(parents=True, exist_ok=False)
    payload = b'['+b','.join(traces)+b']\n'
    (out/'evidence.json.gz').write_bytes(gzip.compress(payload, compresslevel=3, mtime=0))
    for name, data in [('summary', summaries), ('aggregate', results)]:
        (out/(name+'.json')).write_text(json.dumps(data, indent=2)+'\n')


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=16)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--coverage', action='store_true')
    mode.add_argument('--out', type=Path)
    args = parser.parse_args()
    rows = sources(args.source, args.prior)
    jobs = []
    for old, prior in rows:
        print('Pool', old['seed'])
        # Ignore the archived outcome callback. Only addresses are shared with C51.
        items, _, groups = prepare(old, prior)
        coverage(items, groups)
        for _ in range(PER_POOL):
            jobs.append((len(jobs), items, groups, old, prior))
    if args.out:
        run(jobs, args.out, args.workers)
        assert sources(args.source, args.prior) == rows


if __name__ == '__main__':
    main()
