"""C50. Balance queries across count families without consulting forecasts."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from cue_reliability import family, sources, write
from practice_selection import (BUDGETS, ORDERS, POLICIES, average, coverage, measure,
                                practice, prepare, snapshot, test_counts)

C49_EVIDENCE = '47e8d3b259ec464cbd61d0b1bcc0e7d1be13ec619003447afcca17e63813048c'
C49_SUMMARY = '250368e8e749a82148fbbc420d0160a8b2cf4f94989577f78299bb4029efe111'


def balanced_order(items, order):
    """Bucket each usable item by its zero-based occurrence within its family.

    In round k every family with a kth item contributes exactly that item.
    Scanning in permutation order resolves every tie, including after exhaustion.
    """
    seen, rounds = Counter(), defaultdict(list)
    for i in order:
        item = items[i]
        if item['usable']:
            key = family(item['delta'])
            rounds[seen[key]].append(i)
            seen[key] += 1
    return [i for k in range(len(rounds)) for i in rounds[k]]


def novelty(items, reveal, order, targets, budgets=BUDGETS):
    ids = balanced_order(items, order)[:max(budgets)]
    assert len(set(ids)) == len(ids) == max(budgets)
    observations, points = [], {}
    for step, i in enumerate(ids, 1):
        observations.append(reveal(i))
        if step in budgets:
            points[str(step)] = snapshot(observations, targets, len(order), 0)
    return dict(ids=ids, scores=[], points=points)


def compare(items, reveal, groups, shuffle):
    """Run the original C49 policies unchanged. Give Novelty the same permutation."""
    run = practice(items, reveal, groups, shuffle)
    permutation = list(range(len(items)))
    Random(49000+shuffle).shuffle(permutation)
    for key, targets in groups.items():
        order = [i for i in permutation if family(items[i]['delta']) != key]
        run[key]['Novelty'] = novelty(items, reveal, order, targets)
        assert len({t['ids'][0] for t in run[key].values()}) == 1
    return run


def paired(first, second):
    """Compare exact paired scores before any rounding."""
    gaps = [y['brier']-x['brier'] for x, y in zip(first, second, strict=True)]
    return dict(wins=sum(x > 0 for x in gaps), ties=gaps.count(0), losses=sum(x < 0 for x in gaps))


def summarize(items, runs, counts, mode, budget):
    scores = {p: [measure(items, run, counts, mode, p, budget) for run in runs]
              for p in (*POLICIES, 'Novelty')}
    return dict(Random=average(scores['Random']), Disagreement=average(scores['Disagreement']),
                **paired(scores['Disagreement'], scores['Random']),
                Novelty=average(scores['Novelty']),
                comparisons={p: paired(scores['Novelty'], scores[p]) for p in POLICIES})


def evaluate(items, reveal, groups, prior):
    seed = prior['seed']
    runs = [compare(items, reveal, groups, i) for i in range(ORDERS)]
    counts = test_counts(prior)
    report = dict(seed=seed)
    for mode in ('Full', 'Held'):
        report[mode] = {}
        for budget in BUDGETS:
            s = summarize(items, runs, counts, mode, budget)
            report[mode][str(budget)] = s
            print(seed, mode, budget, 'Novelty vs controls', s['comparisons'])
            for p in (*POLICIES, 'Novelty'):
                print(p, {k: round(v, 8) for k, v in s[p].items() if k != 'by_family'}, flush=True)
    # All metrics and paired comparisons are now final.
    row = json.loads(json.dumps(dict(seed=seed, items=items, runs=runs), default=float))
    return row, report


def check_controls(results):
    """Project results to C49's exact stored format, including every selected index."""
    rows, reports = [], []
    for row, report in results:
        runs = [{key: {p: arm[p] for p in POLICIES} for key, arm in run.items()}
                for run in row['runs']]
        rows.append(dict(row, runs=runs))
        original = dict(seed=report['seed'])
        for mode in ('Full', 'Held'):
            original[mode] = {b: {k: v for k, v in s.items() if k not in ('Novelty', 'comparisons')}
                              for b, s in report[mode].items()}
        reports.append(original)
    for data, expected, options in [(rows, C49_EVIDENCE, dict(separators=(',', ':'))),
                                    (reports, C49_SUMMARY, dict(indent=2))]:
        digest = sha256((json.dumps(data, **options)+'\n').encode()).hexdigest()
        if digest != expected:
            raise ValueError(f'C49 control drift: {digest} != {expected}')
        print('C49 exact match', digest)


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
        print('Usable items by family', Counter(family(r['delta']) for r in items if r['usable']))
        jobs.append((items, reveal, groups, prior))
    if args.out:
        results = [evaluate(*job) for job in jobs]
        check_controls(results)
        assert sources(args.source, args.prior) == rows
        write(results, args.out)


if __name__ == '__main__':
    main()
