"""C51. Exchange questions between learners with independent feedback."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean

from ambiguous_context import edit, positions, preferred, pulse, readings, setup
from cue_reliability import family, feedback, sources, write
from practice_selection import (BUDGETS, ORDERS, average, coverage, measure,
                                prepare, query, snapshot, test_counts)

# Canonical projections of C50's Disagreement traces and scores, see check_control.
TRACE = 'bba1290096b62bec6df18a1c5f565a664e3bf023811d14cd95f7df2a69149666'
SCORES = 'df60ab114c41a7cbc174fd28462f60c0287561924c8de336c8c72eeeb023c9cd'
PATHS = ('AA', 'AB', 'BB', 'BA')  # recipient first, selector second


def simulate(items, requests, seed, cues, transform, *, draw_seed=None):
    """Keep the cue convention fixed while drawing independent answers."""
    rng = Random(51000+seed if draw_seed is None else draw_seed)
    log = []
    for r, index in zip(items, requests, strict=True):
        intended, draw, chosen = rng.randrange(2), rng.randrange(4), rng.randrange(2)
        paths = readings(r['raw'])
        order = pulse(preferred(paths, seed), intended, draw)
        cue, start = list(positions(cues, min(map(len, paths))))[index]
        result = edit(paths[chosen], cue, start, transform, learner=True)
        target = edit(paths[intended], cue, start, transform)
        hit = int(result == target)
        assert hit == int(chosen == intended or not r['usable'])
        log.append(dict(cue=order, chosen=chosen, hit=hit))
    return log


def second_stream(items, old, prior, *, draw_seed=None):
    transform, cues = setup(old)
    requests = [r['train']['request'] for r in prior['records'] if len(r['raw']) == 14]
    log = simulate(items, requests, old['seed'], cues, transform, draw_seed=draw_seed)

    def reveal(i):
        assert items[i]['usable']
        t = log[i]
        obs = feedback(items[i]['raw'], t['cue'], t['chosen'], requests[i], t['hit'],
                       cues, transform)
        assert obs.delta == items[i]['delta'] and obs.vote in (0, 1)
        return obs

    return log, reveal


def follow(ids, reveal, targets, budgets=BUDGETS):
    """Fit each prefix from recipient answers. No selector state crosses this boundary."""
    assert len(set(ids)) == len(ids) == max(budgets)
    observations, points = [], {}
    for step, i in enumerate(ids, 1):
        observations.append(reveal(i))
        if step in budgets:
            points[str(step)] = snapshot(observations, targets, 0, 0)
    return dict(ids=list(ids), scores=[], points=points)


def borrow(donor, reveal, targets, budgets=BUDGETS):
    path = follow(donor['ids'], reveal, targets, budgets)
    # Attach schedule construction costs to the finished forecasts for reporting.
    for b, point in path['points'].items():
        for key in ('inspected', 'evaluations'):
            point[key] = donor['points'][b][key]
    return path


def exchange(items, a, b, order, targets, budgets=BUDGETS):
    aa = query(items, a, order, targets, 'Disagreement', budgets)
    bb = query(items, b, order, targets, 'Disagreement', budgets)
    assert aa['ids'][0] == bb['ids'][0]
    ab = borrow(bb, a, targets, budgets)
    ba = borrow(aa, b, targets, budgets)
    assert aa['ids'] == ba['ids'] and bb['ids'] == ab['ids']
    return dict(AA=aa, AB=ab, BB=bb, BA=ba)


def practice(items, a, b, groups, shuffle):
    permutation = list(range(len(items)))
    Random(49000+shuffle).shuffle(permutation)
    run = {}
    for key, targets in groups.items():
        order = [i for i in permutation if family(items[i]['delta']) != key]
        run[key] = exchange(items, a, b, order, targets)
    return run


def paired(own, borrowed):
    gaps = [y-x for x, y in zip(own, borrowed, strict=True)]
    return dict(own=float(mean(own)), borrowed=float(mean(borrowed)),
                wins=sum(g > 0 for g in gaps), ties=gaps.count(0), losses=sum(g < 0 for g in gaps))


def comparisons(losses):
    aa, ab, bb, ba = (losses[p] for p in PATHS)
    own = [(x+y)/2 for x, y in zip(aa, bb, strict=True)]
    other = [(x+y)/2 for x, y in zip(ab, ba, strict=True)]
    return dict(A=paired(aa, ab), B=paired(bb, ba), Both=paired(own, other))


def overlap(group, budget):
    first, second = (set(group[k]['ids'][:budget]) for k in ('AA', 'BB'))
    assert len(first) == len(second) == budget
    return Fraction(len(first & second), budget)


def summarize(items, runs, counts, mode, budget):
    scores = {p: [measure(items, r, counts, mode, p, budget) for r in runs] for p in PATHS}
    losses = {p: [row['brier'] for row in rows] for p, rows in scores.items()}
    shared = mean(overlap(g, budget) for run in runs for key, g in run.items()
                  if (key == 'Full') == (mode == 'Full'))
    return dict(**{p: average(v) for p, v in scores.items()},
                comparisons=comparisons(losses), overlap=float(shared))


def evaluate(items, a, groups, old, prior):
    seed = old['seed']
    log, b = second_stream(items, old, prior)
    runs = [practice(items, a, b, groups, i) for i in range(ORDERS)]
    assert any(r['Full']['AA']['ids'] != r['Full']['BB']['ids'] for r in runs)
    counts = test_counts(prior)
    summary = dict(seed=seed)
    for mode in ('Full', 'Held'):
        summary[mode] = {}
        for budget in BUDGETS:
            s = summarize(items, runs, counts, mode, budget)
            summary[mode][str(budget)] = s
            print(seed, mode, budget, 'overlap', s['overlap'], s['comparisons'], flush=True)
    row = dict(seed=seed, items=items, simulated=log, runs=runs)
    return json.loads(json.dumps(row, default=float)), summary


def check_control(results):
    """Project the AA control to C50's rows and score breakdowns before publishing."""
    traces, scores = [], []
    for row, report in results:
        runs = [{k: g['AA'] for k, g in r.items()} for r in row['runs']]
        traces.append(dict(seed=row['seed'], items=row['items'], runs=runs))
        scores.append({mode: {k: s['AA'] for k, s in report[mode].items()}
                       for mode in ('Full', 'Held')})
    for data, expected in ((traces, TRACE), (scores, SCORES)):
        digest = sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        if digest != expected:
            raise ValueError(f'C50 Disagreement drift: {digest} != {expected}')
        print('C50 Disagreement exact match', digest)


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
        jobs.append((items, reveal, groups, old, prior))
    if args.out:
        results = [evaluate(*job) for job in jobs]
        check_control(results)
        assert sources(args.source, args.prior) == rows
        write(results, args.out)


if __name__ == '__main__':
    main()
