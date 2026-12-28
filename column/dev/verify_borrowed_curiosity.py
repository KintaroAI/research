"""Read-only C51 audit. Rebuild both schedules and cross them with both answer streams."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from verify_ambiguous_context import edit, order, targets
from verify_cue_reliability import PRIOR, family, reconstruct
from verify_discover_groups import load
from verify_family_balance import paired
from verify_practice_selection import BUDGETS, average, cases_by_delta, compare, replay, score
from verify_split_effects import SOURCE

PATHS = ('AA', 'AB', 'BB', 'BA')


def simulate(prior, records, original):
    """Rebuild B from board geometry at A's edit addresses, including skipped items."""
    seed = prior['seed']
    rng = Random(51000 + seed)
    feedback, stream = [], []
    for rec, (delta, _, answer_a) in zip(records, original, strict=True):
        paths = rec['paths']
        _, requests = targets(rec['raw'], paths, prior['cues'])
        op, start, outcomes = requests[rec['train']['request']]
        boards = [edit(path, op, start, True) for path in paths]
        assert boards == outcomes
        truth, draw, chosen = rng.randrange(2), rng.randrange(4), rng.randrange(2)
        cue = order(seed, truth, paths, draw)
        hit = int(boards[chosen] == outcomes[truth])
        feedback.append(dict(cue=cue, chosen=chosen, hit=hit))
        # Decode only from the observed match and whether the two predictions differ.
        usable = boards[0] != boards[1]
        assert usable == (answer_a is not None)
        answer = (chosen if hit else 1-chosen) if usable else None
        assert answer == truth if usable else hit == 1
        stream.append((delta, cue, answer))
    return feedback, stream


def borrow(recipient, schedule, deltas):
    """Replay from a fresh prior. The donor supplies indices and incurs selection costs."""
    path = replay(recipient, schedule['ids'], deltas, active=False)
    assert path['ids'] == schedule['ids'] and not path['scores']
    for budget, point in path['points'].items():
        for key in ('inspected', 'evaluations'):
            point[key] = schedule['points'][budget][key]
    return path


def trajectories(a, b, labels, groups, shuffle):
    permutation = list(range(429))
    Random(49000 + shuffle).shuffle(permutation)
    run = {}
    for key, deltas in groups.items():
        pool = [i for i in permutation if labels[i] != key]
        aa = replay(a, pool, deltas, active=True)
        bb = replay(b, pool, deltas, active=True)
        paths = run[key] = dict(AA=aa, AB=borrow(a, bb, deltas), BB=bb, BA=borrow(b, aa, deltas))
        first = next(i for i in pool if a[i][2] is not None)
        for path in paths.values():
            ids = path['ids']
            assert ids[0] == first and len(set(ids)) == len(ids) == max(BUDGETS)
            assert all(labels[i] != key and a[i][2] is not None for i in ids)
    return run


def comparison(own, borrowed):
    return dict(own=average([r['brier'] for r in own]),
                borrowed=average([r['brier'] for r in borrowed]), **paired(own, borrowed))


def reciprocal(left, right):
    """Pair within each shuffle before counting wins, ties and losses."""
    return [dict(brier=(a['brier'] + b['brier']) / 2)
            for a, b in zip(left, right, strict=True)]


def summary(runs, labels, test, families, held, budget):
    rows = {p: [score(r, p, budget, held, labels, test, families) for r in runs] for p in PATHS}
    result = {p: average(rows[p]) for p in PATHS}
    result['comparisons'] = dict(
        A=comparison(rows['AA'], rows['AB']),
        B=comparison(rows['BB'], rows['BA']),
        Both=comparison(reciprocal(rows['AA'], rows['BB']), reciprocal(rows['AB'], rows['BA'])))
    folds = families if held else ['Full']
    common = sum(len(set(r[k]['AA']['ids'][:budget]).intersection(r[k]['BB']['ids'][:budget]))
                 for r in runs for k in folds)
    result['overlap'] = Fraction(common, budget * len(folds) * len(runs))
    return result


def audit(old, prior, row, report):
    seed = old['seed']
    assert seed == prior['seed'] == row['seed'] == report['seed']
    assert set(row) == {'seed', 'items', 'simulated', 'runs'} and len(row['runs']) == 32
    a, strings = reconstruct(old, prior)
    records = [r for r in prior['records'] if len(r['raw']) == 14]
    items = [dict(raw=r['raw'], delta=list(d), usable=y is not None)
             for r, (d, _, y) in zip(records, a, strict=True)]
    assert sum(item['usable'] for item in items) == (273, 269)[seed]
    compare(items, row['items'], f'seed {seed}/items')
    feedback, b = simulate(prior, records, a)
    compare(feedback, row['simulated'], f'seed {seed}/simulated')
    labels = [family(d) for d, _, _ in a]
    test = cases_by_delta(seed, strings)
    families = sorted({family(d) for d in test})
    assert len(families) == 7
    groups = {'Full': list(test), **{k: [d for d in test if family(d) == k] for k in families}}
    runs = []
    for i, actual in enumerate(row['runs']):
        run = trajectories(a, b, labels, groups, i)
        compare(run, actual, f'seed {seed}/shuffle {49000+i}')
        runs.append(run)
    changed = {k: sum(r[k]['AA']['ids'] != r[k]['BB']['ids'] for r in runs) for k in groups}
    print('Seed', seed, 'shuffles with distinct schedules', changed)
    assert changed['Full'] and any(changed[k] for k in families)
    expected = dict(seed=seed)
    for mode in ('Full', 'Held'):
        expected[mode] = {}
        for budget in BUDGETS:
            s = summary(runs, labels, test, families, mode == 'Held', budget)
            expected[mode][str(budget)] = s
            print(seed, mode, budget, 'Brier', {p: round(float(s[p]['brier']), 9) for p in PATHS},
                  'overlap', round(float(s['overlap']), 6), 'Own wins/ties/losses',
                  {k: (v['wins'], v['ties'], v['losses']) for k, v in s['comparisons'].items()})
    compare(expected, report, f'seed {seed}/summary')
    return expected


def decisions(results):
    for mode in ('Full', 'Held'):
        later = [r[mode][b]['comparisons'] for r in results for b in ('32', '64')]
        winners = {}
        for key in ('A', 'B', 'Both'):
            gaps = [s[key]['own'] - s[key]['borrowed'] for s in later]
            winners[key] = ('Own' if max(gaps) < 0 else 'Borrowed' if min(gaps) > 0
                            else 'mixed or tied')
        verdict = winners['A'] if winners['A'] == winners['Both'] else 'mixed or tied'
        print(mode, 'consistent direction over both logs at 32 and 64', winners,
              'primary and reciprocal together', verdict)


def verify(source, prior, out):
    if not __debug__:
        raise RuntimeError('Enable assertions for verification')
    for root, digest in ((source, SOURCE), (prior, PRIOR)):
        assert sha256((root/'evidence.json').read_bytes()).hexdigest() == digest
    reports = json.loads((out/'summary.json').read_text())
    rows = zip(load(source), load(prior), load(out), reports, strict=True)
    decisions([audit(*r) for r in rows])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'prior', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    verify(**vars(parser.parse_args()))
