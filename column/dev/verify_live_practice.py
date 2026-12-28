"""Replay C58 independently from the two seeds using the C54 audit cell."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch

from verify_cell_curiosity import Cell, compare, forecast, metrics
from verify_prototype_swaps import read_checked


SEEDS = (44, 45)
POLICIES = ('Random', 'Shared', 'Corrected', 'Periodic')
CHECKS = (0, 16, 64, 256, 1024, 4096)
PRACTICE = 8 * CHECKS[-1]


def scenes(seed):
    """Extend the C54 draw order, with held-out draws after the last candidate."""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((2, 4, 8)).astype(np.float32)
    for center in centers.reshape(-1, 8):
        center /= np.linalg.norm(center)
    labels = np.empty((PRACTICE + 4096, 2), dtype=np.int64)
    fields = np.empty((*labels.shape, 8), dtype=np.float32)
    for i, side in np.ndindex(labels.shape):
        label = labels[i, side] = rng.integers(4)
        fields[i, side] = centers[side, label] + .2 * rng.standard_normal(8).astype(np.float32)
    x = torch.from_numpy(fields)
    return x / x.norm(dim=-1, keepdim=True), torch.from_numpy(labels)


def votes(group, field):
    original, ids = forecast(group, field)
    # Each cell estimates its own exposure. Scale only rows with multiple labels.
    evidence = torch.stack([cell.counts for cell in group]) - 1
    total = evidence.sum(2, keepdim=True)
    mixed = (evidence > 0).sum(2) > 1
    rows = (evidence / (1 + evidence.sum(1, keepdim=True)))[mixed]
    evidence[mixed] = rows * (total[mixed] / rows.sum(1, keepdim=True))
    assert (evidence.sum(2, keepdim=True) - total).abs().max() < 1e-12
    table = (evidence + 1) / (total + 4)
    adjusted = torch.stack([table[i, index] for i, index in enumerate(ids)])
    return original, adjusted, ids


def disagreement(p):
    return (p - p.mean(0)).square().mean(0).sum(1).tolist()


def choose(step, policy, scores, adjusted):
    if policy == 'Random' or (policy == 'Periodic' and step % 4 == 0):
        return 0
    left, right = adjusted if policy == 'Corrected' else scores
    return max(range(8), key=lambda i: left[i] + right[i])


def decision(groups, fields, step, policy):
    scores, adjusted, ids = [], [], []
    for side, group in enumerate(groups):
        p, q, winners = votes(group, fields[:, side])
        scores.append(disagreement(p))
        adjusted.append(disagreement(q))
        ids.append(winners)
    return choose(step, policy, scores, adjusted), scores, adjusted, ids


def state(groups):
    return [[{k: v.tolist() for k, v in vars(cell).items()} for cell in group]
            for group in groups]


def evaluate(groups, inputs, labels, practice, previous):
    views = [votes(group, inputs[:, s]) for s, group in enumerate(groups)]
    for s, group in enumerate(groups):
        for cell in group:
            assert (cell.counts - 1).sum(0).tolist() == practice[s]
    targets = labels @ torch.tensor([4, 1])
    totals = [torch.bincount(y, minlength=4).tolist() for y in labels.T]
    result = {}
    for i, name in enumerate(('Original', 'Adjusted')):
        left, right = (view[i].mean(0) for view in views)
        hits = []
        for p, y in zip((left, right), labels.T, strict=True):
            hits.append(torch.bincount(y[p.argmax(1) == y], minlength=4).tolist())
        pair = (left[:, :, None] * right[:, None, :]).flatten(1)
        correct = pair.argmax(1) == targets
        before = previous.get(name, correct)
        previous[name] = correct
        brier, _ = metrics(pair, targets)
        result[name] = dict(brier=brier, correct=int(correct.sum()),
                            lost=int((before & ~correct).sum()), gained=int((~before & correct).sum()),
                            practice=[row.copy() for row in practice], hits=hits, totals=totals)
    return result


def replay(out, seed, policy, digest):
    torch.set_num_threads(1)
    name = f'{seed}-{policy}.json'
    trace = read_checked(out, name, digest)
    x, y = scenes(seed)
    gen = torch.Generator().manual_seed(seed)
    groups = [[Cell(gen) for _ in range(4)] for _ in range(2)]
    practice = [[0] * 4 for _ in groups]
    previous, states, tests, steps = {}, {}, {}, []
    for step in range(CHECKS[-1] + 1):
        if step:
            start = (step - 1) * 8
            choice, scores, adjusted, ids = decision(groups, x[start:start+8], step, policy)
            # No label is consulted until both sets of scores and the common choice are fixed.
            index = start + choice
            answers = y[index].tolist()
            winners = []
            for s, group in enumerate(groups):
                practice[s][answers[s]] += 1
                winners.append([cell.observe(x[index, s], answers[s], int(nearest[choice]))
                                for cell, nearest in zip(group, ids[s], strict=True)])
            steps.append(dict(step=step, chosen=choice, answers=answers, winners=winners,
                              scores=scores, adjusted=adjusted))
        if step in CHECKS:
            assert all(sum(row) == step for row in practice)
            states[str(step)] = state(groups)
            tests[str(step)] = evaluate(groups, x[PRACTICE:], y[PRACTICE:], practice, previous)
            assert states[str(step)] == state(groups)

    compare(dict(seed=seed, policy=policy, steps=steps, states=states), trace, name)
    # Float tolerance must never excuse a different winner on a near tie.
    for row in trace['steps']:
        assert row['chosen'] == choose(row['step'], policy, row['scores'], row['adjusted'])
    return tests, [row['chosen'] for row in steps]


def verify(out):
    if not __debug__:
        raise RuntimeError('Enable assertions for verification')
    runs = list(product(SEEDS, POLICIES))
    pending = {'summary.json', 'comparison.html'} | {f'{s}-{p}.json' for s, p in runs}
    hashes = {}
    for line in (out / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split()
        pending.remove(name)
        hashes[name] = digest
    assert not pending, pending
    read_checked(out, 'comparison.html', hashes['comparison.html'])
    saved = read_checked(out, 'summary.json', hashes['summary.json'])
    with ProcessPoolExecutor(max_workers=len(runs)) as pool:
        workers = {(s, p): pool.submit(replay, out, s, p, hashes[f'{s}-{p}.json']) for s, p in runs}
        expected = []
        for seed in SEEDS:
            tests, choices = {}, {}
            for policy in POLICIES:
                tests[policy], choices[policy] = workers[seed, policy].result()
            expected.append(dict(seed=seed, runs=tests))
            for base in ('Shared', 'Random'):
                changed = [a != b for a, b in zip(choices['Corrected'], choices[base], strict=True)]
                print(seed, 'Corrected vs', base, 'changed choices through 64 and 4096',
                      sum(changed[:64]), sum(changed))
    compare(expected, saved, 'summary')
    print('Verified 10 files against SHA256SUMS, 32768 decisions, 65536 labels,',
          '262144 cell updates, 48 snapshots and 96 frozen evaluations')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    verify(parser.parse_args().out)
