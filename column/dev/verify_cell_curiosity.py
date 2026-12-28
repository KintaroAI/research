"""Read-only C54 audit from the seed streams, without experiment imports."""
import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

import numpy as np
import torch


POLICIES = ('Random', 'Independent', 'Shared', 'Late', 'Spaced')
CHECKPOINTS = (0, 8, 16, 32, 56, 64)


def compare(expected, saved, path):
    """Require all and only the planned fields, with exact discrete values."""
    assert type(expected) is type(saved), (path, type(expected), type(saved))
    if isinstance(expected, dict):
        assert expected.keys() == saved.keys(), (path, expected.keys() ^ saved.keys())
        for key, item in expected.items():
            compare(item, saved[key], f'{path}/{key}')
    elif isinstance(expected, list):
        assert len(expected) == len(saved), (path, len(expected), len(saved))
        for i, item in enumerate(expected):
            compare(item, saved[i], f'{path}/{i}')
    elif isinstance(expected, float):
        assert isclose(expected, saved, abs_tol=1e-13, rel_tol=1e-13), (path, expected, saved)
    else:
        assert expected == saved, (path, expected, saved)


def scenes(seed):
    """C16 draws the centers first, then alternates one label and eight noise draws."""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((2, 4, 8)).astype(np.float32)
    for center in centers.reshape(-1, 8):
        center /= np.linalg.norm(center)
    labels = np.empty((512 + 4096, 2), dtype=np.int64)
    fields = np.empty((*labels.shape, 8), dtype=np.float32)
    for i, side in np.ndindex(labels.shape):
        y = labels[i, side] = rng.integers(4)
        fields[i, side] = centers[side, y] + .2 * rng.standard_normal(8).astype(np.float32)
    x = torch.from_numpy(fields)
    return x / x.norm(dim=-1, keepdim=True), torch.from_numpy(labels)


class Cell:
    def __init__(self, generator):
        w = torch.randn(8, 8, generator=generator)
        self.prototypes = w / w.norm(dim=1, keepdim=True)
        self.usage = torch.full((8,), 1/8)
        self.counts = torch.ones(8, 4, dtype=torch.float64)

    def read(self, inputs):
        ids = torch.softmax((inputs @ self.prototypes.T) / .3, dim=1).argmax(dim=1)
        rows = self.counts[ids]
        return rows / rows.sum(dim=1, keepdim=True), ids

    def observe(self, x, label, nearest):
        # Only recruitment of a different prototype bypasses usage damping.
        match = (x * self.prototypes[nearest]).sum().item()
        winner = int(self.usage.argmin()) if match < .5 else nearest
        rate = .2
        if winner == nearest:
            rate = .2 / (1 + 8 * self.usage[winner])
        w = self.prototypes[winner]
        w.add_(rate * (x - w))
        w.div_(w.norm())
        self.usage.mul_(.99)
        self.usage[winner] += .01
        self.counts[winner, label] += 1
        return winner


def forecast(group, inputs):
    predictions, ids = zip(*(cell.read(inputs) for cell in group))
    return torch.stack(predictions), ids


def practice(groups, inputs, labels, policy, step):
    scores, means, units = [], [], []
    for side, group in enumerate(groups):
        p, ids = forecast(group, inputs[:, side])
        means.append(p.mean(dim=0))
        # Preserve float64 reduction order, since near ties can change the selected ID.
        scores.append((p - means[-1]).square().mean(dim=0).sum(dim=1).tolist())
        units.append(ids)

    local = [max(range(8), key=row.__getitem__) for row in scores]
    private = (policy == 'Independent' or (policy == 'Late' and step > 56)
               or (policy == 'Spaced' and step % 8 == 0))
    if private:
        chosen = local
    elif policy == 'Random':
        chosen = [0, 0]
    else:
        chosen = [max(range(8), key=lambda i: scores[0][i] + scores[1][i])] * 2
    predictions = [means[s][i].tolist() for s, i in enumerate(chosen)]
    answers = [int(labels[i, s]) for s, i in enumerate(chosen)]
    winners = []
    for s, i in enumerate(chosen):
        winners.append([cell.observe(inputs[i, s], answers[s], int(ids[i]))
                        for cell, ids in zip(groups[s], units[s], strict=True)])
    return dict(step=step, shared=not private, scores=scores, local=local, chosen=chosen,
                predictions=predictions, answers=answers, winners=winners)


def metrics(p, y):
    # ||p - e_y||² = ||p||² + 1 - 2 p_y.
    assert p.size(0) == len(y) == 4096
    loss = 1 + p.square().sum(dim=1) - 2 * p[range(len(y)), y]
    return loss.mean().item(), int((p.argmax(dim=1) == y).sum()) / len(y)


def evaluate(groups, inputs, labels, history):
    used, means, local_brier, local_accuracy = [], [], [], []
    for s, group in enumerate(groups):
        p, ids = forecast(group, inputs[:, s])
        used.append([len(torch.unique(w)) for w in ids])
        means.append(p.mean(dim=0))
        loss, acc = metrics(means[s], labels[:, s])
        local_brier.append(loss)
        local_accuracy.append(acc)
    joint = torch.stack([means[0][:, i//4] * means[1][:, i%4] for i in range(16)], dim=1)
    brier, accuracy = metrics(joint, labels @ torch.tensor([4, 1]))
    if not history:
        assert brier == 15/16 and local_brier == [.75, .75]
    requests = {(r['step'], i) for r in history for i in r['chosen']}
    overrides = [sum(r['chosen'][s] != r['local'][s] for r in history) for s in range(2)]
    return dict(brier=brier, accuracy=accuracy, used=used, local_brier=local_brier,
                local_accuracy=local_accuracy, distinct=len(requests), overrides=overrides,
                private=sum(not r['shared'] for r in history),
                different=sum(r['chosen'][0] != r['chosen'][1] for r in history),
                conflicts=sum(r['local'][0] != r['local'][1] for r in history))


def replay(seed, policy, x, y):
    gen = torch.Generator().manual_seed(seed)
    groups = [[Cell(gen) for _ in range(4)] for _ in range(2)]
    history, states, tests = [], {}, {}
    for t in range(65):
        if t:
            batch = slice(8 * (t - 1), 8 * t)
            history.append(practice(groups, x[batch], y[batch], policy, t))
        if t in CHECKPOINTS:
            states[str(t)] = [[{k: v.tolist() for k, v in vars(c).items()} for c in group]
                              for group in groups]
            tests[str(t)] = evaluate(groups, x[512:], y[512:], history)
    return dict(steps=history, states=states), tests


def contrasts(reports):
    for a, b in [('Independent', 'Random'), ('Shared', 'Random'), ('Shared', 'Independent'),
                 ('Late', 'Shared'), ('Spaced', 'Shared'), ('Spaced', 'Late')]:
        points = ('32', '64') if b == 'Random' else ('64',)
        pairs = [(r[a][t], r[b][t]) for r in reports for t in points]
        delta = [l['brier'] - r['brier'] for l, r in pairs]
        cost = [l['distinct'] - r['distinct'] for l, r in pairs]
        verdict = 'gain' if max(delta) < 0 else 'harm' if min(delta) > 0 else 'mixed'
        print(a, 'minus', b, verdict, 'Brier', [round(d, 8) for d in delta], 'requests', cost)


def verify(out):
    if not __debug__:
        raise RuntimeError('Enable assertions for verification')
    torch.set_num_threads(1)
    manifest = out / 'SHA256SUMS'
    if manifest.exists():
        pending = {'evidence.json', 'summary.json', 'comparison.html'}
        for line in manifest.read_text().splitlines():
            digest, name = line.split()
            pending.remove(name)
            assert sha256((out / name).read_bytes()).hexdigest() == digest, name
        assert not pending, pending
        print('Verified both JSON files and viewer against SHA256SUMS')

    evidence = json.loads((out / 'evidence.json').read_text())
    summary = json.loads((out / 'summary.json').read_text())
    reports = []
    for seed, saved, report in zip((42, 43), evidence, summary, strict=True):
        x, y = scenes(seed)
        runs, tests = {}, {}
        for policy in POLICIES:
            runs[policy], tests[policy] = replay(seed, policy, x, y)
        compare(dict(seed=seed, runs=runs), saved, f'{seed}/evidence')
        compare(dict(seed=seed, runs=tests), report, f'{seed}/summary')
        for arm, n in [('Late', 56), ('Spaced', 7)]:
            shared = saved['runs']['Shared']
            assert saved['runs'][arm]['steps'][:n] == shared['steps'][:n], (seed, arm)
            for t in CHECKPOINTS:
                if t <= n:
                    assert saved['runs'][arm]['states'][str(t)] == shared['states'][str(t)]
        reports.append(tests)
        print('Verified seed', seed, 'with 320 decisions, 2560 cell updates and 30 frozen tests')
    contrasts(reports)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    verify(parser.parse_args().out)
