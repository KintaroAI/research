"""Read-only C59 reconstruction with the C54 audit cell and C58 audit generator."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path

import torch

from verify_cell_curiosity import Cell, compare, forecast, metrics
from verify_live_practice import disagreement, scenes, state
from verify_prototype_swaps import read_checked


SEEDS = (44, 45)
TESTS = (0, 16, 64, 256, 1024, 4096)
PERIODIC = {4*i+j for i in range(1024) for j in (1, 2, 3)}
GUIDED = dict(Random=set(), Periodic=PERIODIC, Early=PERIODIC & set(range(65)),
              Late=PERIODIC & set(range(4033, 4097)))
C58_MANIFEST = '76c97f67ef6c720531f3e14e40c0b0642f36bbf2493f78f5c61058368df9fdde'


def evaluate(groups, x, y, history, previous):
    hits, totals, means, practice = [], [], [], []
    for s, group in enumerate(groups):
        counts = [sum(r['answers'][s] == k for r in history) for k in range(4)]
        for cell in group:
            assert (cell.counts - 1).sum(0).tolist() == counts
        practice.append(counts)
        votes, _ = forecast(group, x[:, s])
        p = votes.mean(0)
        means.append(p)
        right = p.argmax(1) == y[:, s]
        labels = [y[:, s] == k for k in range(4)]
        hits.append([int((right & mask).sum()) for mask in labels])
        totals.append([int(mask.sum()) for mask in labels])
    pair = torch.stack([means[0][:, i//4] * means[1][:, i%4] for i in range(16)], dim=1)
    targets = y @ torch.tensor([4, 1])
    brier, _ = metrics(pair, targets)
    cases = set((pair.argmax(1) == targets).nonzero().flatten().tolist())
    if previous is None:
        previous = cases
    row = dict(correct=len(cases), brier=brier, lost=len(previous-cases),
               gained=len(cases-previous), practice=practice, hits=hits, totals=totals)
    return row, cases


def replay(out, seed, policy, digest, control, old):
    torch.set_num_threads(1)
    name = f'{seed}-{policy}.json'
    saved = read_checked(out, name, digest)
    x, y = scenes(seed)
    gen = torch.Generator().manual_seed(seed)
    groups = [[Cell(gen) for _ in range(4)] for _ in range(2)]
    history, states, scores, cases = [], {}, {}, {}
    previous = None
    for t in range(4097):
        if t:
            offset = (t-1)*8
            views = [forecast(group, x[offset:offset+8, s]) for s, group in enumerate(groups)]
            local = [disagreement(votes) for votes, _ in views]
            combined = [sum(pair) for pair in zip(*local, strict=True)]
            choice = combined.index(max(combined)) if t in GUIDED[policy] else 0
            # Only the chosen labels enter this replay.
            i = offset + choice
            answers = y[i].tolist()
            winners = [[c.observe(x[i, s], answers[s], int(ids[choice]))
                        for c, ids in zip(group, views[s][1], strict=True)]
                       for s, group in enumerate(groups)]
            history.append(dict(step=t, chosen=choice, scores=local, answers=answers, winners=winners))
        key = str(t)
        if t == 4032 or t in TESTS:
            states[key] = state(groups)
        if t in TESTS:
            scores[key], previous = evaluate(groups, x[-4096:], y[-4096:], history, previous)
            cases[key] = previous
            assert states[key] == state(groups)
    expected = dict(seed=seed, policy=policy, steps=history, states=states)
    compare(expected, saved, name)
    assert expected == saved, (name, 'expected exact state, choices and scores including near ties')
    base, n = {'Early': ('Periodic', 64), 'Late': ('Random', 4032)}.get(policy, (policy, 4096))
    source = f'{seed}-{base}.json'
    ref = read_checked(control, source, old[source])
    for row, control_row in zip(history[:n], ref['steps'][:n], strict=True):
        assert row == {k: v for k, v in control_row.items() if k != 'adjusted'}
    for k, cells in ref['states'].items():
        if int(k) <= n:
            assert states[k] == cells
    return scores, cases, {row['step'] for row in history if row['chosen']}


def follow(cases):
    early, random = cases['Early'], cases['Random']
    history = {str(t): {} for t in TESTS if t >= 64}
    for name, other in [('Early', 'Random'), ('Random', 'Early')]:
        start = cases[name]['64'] - cases[other]['64']
        held = start.copy()
        for key in history:
            a, b = early[key], random[key]
            held.intersection_update(cases[name][key])
            history[key][name] = dict(both=len(start & a & b), neither=len(start - a - b),
                                      early=len((start & a) - b), random=len((start & b) - a),
                                      continuous=len(held))
    return history


def decision(data):
    hits, loss, later, sustained = [], [], [], []
    for seed in data:
        e, r, l = (seed['runs'][p] for p in ('Early', 'Random', 'Late'))
        assert e['64']['correct'] > r['64']['correct'] and e['64']['changed'] > 0
        sustained.extend(e[t]['correct'] > r[t]['correct'] for t in seed['cohorts'])
        hits.append(e['4096']['correct'] - r['4096']['correct'])
        loss.append(e['4096']['brier'] - r['4096']['brier'])
        later.append(e['4096']['correct'] >= l['4096']['correct']
                     and e['4096']['brier'] < l['4096']['brier'])
    result = 'inconclusive'
    if min(hits) >= 0 and max(loss) <= 0:
        result = 'match'
    if max(hits) < 0 or min(loss) > 0:
        result = 'cost'
    return dict(match=result, sustained=all(sustained), prefer_early=all(later))


def manifest(folder):
    lines = (folder / 'SHA256SUMS').read_text().splitlines()
    hashes = {name: h for h, name in (line.split() for line in lines)}
    assert len(hashes) == len(lines)
    return hashes


def verify(control, out):
    if not __debug__:
        raise RuntimeError('Enable assertions')
    assert sha256((control / 'SHA256SUMS').read_bytes()).hexdigest() == C58_MANIFEST
    old = manifest(control)
    baseline = read_checked(control, 'summary.json', old['summary.json'])
    hashes = manifest(out)
    trials = list(product(SEEDS, GUIDED))
    assert hashes.keys() == {'summary.json', 'comparison.html'} | {f'{s}-{p}.json' for s, p in trials}
    read_checked(out, 'comparison.html', hashes['comparison.html'])
    saved = read_checked(out, 'summary.json', hashes['summary.json'])
    data = []
    with ProcessPoolExecutor(max_workers=len(trials)) as pool:
        jobs = {(s, p): pool.submit(replay, out, s, p, hashes[f'{s}-{p}.json'], control, old)
                for s, p in trials}
        for seed, reference in zip(SEEDS, baseline, strict=True):
            assert seed == reference['seed']
            runs, cases = {}, {}
            for policy in GUIDED:
                runs[policy], cases[policy], changed = jobs[seed, policy].result()
                if policy in ('Random', 'Periodic'):
                    control_scores = {t: r['Original'] for t, r in reference['runs'][policy].items()}
                    compare(runs[policy], control_scores, f'{seed}/{policy}/C58')
                for t, row in runs[policy].items():
                    used = set(range(1, int(t) + 1))
                    row.update(guided=len(GUIDED[policy] & used), changed=len(changed & used),
                               won=len(cases[policy][t] - cases['Random'][t]),
                               missed=len(cases['Random'][t] - cases[policy][t]))
            data.append(dict(seed=seed, runs=runs, cohorts=follow(cases)))
            print(seed, 'replayed 16384 requests, 32768 labels, 131072 updates, 28 states, 24 tests')
    compare(dict(seeds=data, decision=decision(data)), saved, 'summary')
    print('All C59 files, paired outcomes and decision checks passed', decision(data))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    verify(**vars(parser.parse_args()))
