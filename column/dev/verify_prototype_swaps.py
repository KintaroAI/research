"""Reconstruct C56 from pinned C55 snapshots and C54's independent scene generator."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from verify_cell_curiosity import compare, scenes


C55 = {
    'evidence.json': '510195e87b273a60210ec1fe09dddcaef68ab6d43c65386e337c576fa08a4c0b',
    'summary.json': 'c65b3692dbd9c990473f7835c6e2aa985319f1e67a75bc756b029416f5896203',
    'coverage.json': '553391c29de8b1e690bf608ff5340c73388daad1a7c301124dd5f856965a5ad3',
}
STEPS = ('16', '64')
POLICIES = ('Random', 'Shared', 'Warmup', 'Periodic')


def read_checked(folder, name, digest):
    data = (folder / name).read_bytes()
    assert sha256(data).hexdigest() == digest, folder / name
    if name.endswith('.json'):
        return json.loads(data)


def read_summary(out):
    pending = {'summary.json', 'comparison.html'}
    for line in (out / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split()
        pending.remove(name)
        data = read_checked(out, name, digest)
        if name == 'summary.json':
            summary = data
    assert not pending, pending
    return summary


def group(field, side, states):
    # Get winners without consulting counts, then apply each table at those same IDs.
    ids, tables = {}, {}
    for step in STEPS:
        cells = states[step][side]
        weights = torch.tensor([c['prototypes'] for c in cells], dtype=torch.float32)
        ids[step] = [torch.softmax((field @ w.T) / .3, 1).argmax(1) for w in weights]
        counts = torch.tensor([c['counts'] for c in cells], dtype=torch.float64)
        tables[step] = counts / counts.sum(-1, keepdim=True)

    predictions = {}
    for p in STEPS:
        for v in STEPS:
            votes = [tables[v][cell, index] for cell, index in enumerate(ids[p])]
            predictions[f'{p}-{v}'] = torch.stack(votes).mean(0)
    same = (torch.stack(ids['16']) == torch.stack(ids['64'])).all(0)
    for v in STEPS:
        assert torch.equal(predictions[f'16-{v}'][same], predictions[f'64-{v}'][same])
    return predictions, same


def record(predictions, targets, same):
    correct = {key: p.argmax(1) == targets for key, p in predictions.items()}
    before, after = correct['16-16'], correct['64-64']
    scores = {}
    for key, p in predictions.items():
        top = p.max(1, keepdim=True).values
        tied = (p == top).sum(1) > 1
        brier = 1 + p.square().sum(1) - 2 * p[range(len(targets)), targets]
        hit = correct[key]
        scores[key] = dict(correct=int(hit.sum()), brier=brier.mean().item(),
                           ties=int(tied.sum()), lost=int((before & ~hit).sum()),
                           gained=int((~before & hit).sum()))

    # Index each loss by the two isolated errors. 00 means neither change sufficed.
    lost, gained = before & ~after, ~before & after
    votes, locations = correct['16-64'], correct['64-16']
    code = 2 * (~votes).long() + (~locations).long()
    bins = torch.bincount(code[lost], minlength=4).tolist()
    breakdown = dict(zip(('together', 'locations', 'votes', 'either'), bins, strict=True))
    assert sum(bins) == scores['64-64']['lost']
    assert (code[lost & same] == 2).all()
    retained = dict(votes=int((gained & votes).sum()), locations=int((gained & locations).sum()))
    return dict(total=len(targets), scores=scores, breakdown=breakdown,
                same_ids=int((lost & same).sum()), retained=retained)


def check_intact(rows, key, brier, accuracy):
    assert sum(r['total'] for r in rows) == 4096
    loss = sum(r['scores'][key]['brier'] * r['total'] for r in rows)
    hits = sum(r['scores'][key]['correct'] for r in rows)
    assert abs(loss / 4096 - brier) <= 1e-12, (key, loss / 4096, brier)
    assert hits / 4096 == accuracy, (key, hits, accuracy)


def reconstruct(x, y, states, summary, coverage):
    result, forecasts, unchanged = {}, [], []
    for side, name in enumerate(('left', 'right')):
        p, same = group(x[:, side], side, states)
        forecasts.append(p)
        unchanged.append(same)
        target = y[:, side]
        rows = []
        for label in range(4):
            mask = target == label
            rows.append(record({k: v[mask] for k, v in p.items()}, target[mask], same[mask]))
        result[name] = rows
        for step in STEPS:
            key = f'{step}-{step}'
            check_intact(rows, key, summary[step]['local_brier'][side],
                         summary[step]['local_accuracy'][side])
            for row, original in zip(rows, coverage[step][side], strict=True):
                assert row['total'] == original['total']
                assert row['scores'][key]['correct'] == original['correct']

    left, right = forecasts
    joint = {k: (left[k].unsqueeze(2) * right[k].unsqueeze(1)).flatten(1) for k in left}
    result['joint'] = record(joint, y @ torch.tensor([4, 1]), unchanged[0] & unchanged[1])
    for step in STEPS:
        check_intact([result['joint']], f'{step}-{step}', summary[step]['brier'],
                     summary[step]['accuracy'])
    return result


def verify(control, out):
    if not __debug__:
        raise RuntimeError('Enable assertions for verification')
    torch.set_num_threads(1)
    files = [read_checked(control, name, digest) for name, digest in C55.items()]
    saved = read_summary(out)
    print('Verified C55 evidence, summary and coverage hashes and C56 SHA256SUMS')
    for seed, trace, scores, patterns, actual in zip((42, 43), *files, saved, strict=True):
        assert trace['seed'] == scores['seed'] == patterns['seed'] == seed
        x, y = scenes(seed)
        runs = {}
        for policy in POLICIES:
            runs[policy] = reconstruct(x[512:], y[512:], trace['runs'][policy]['states'],
                                       scores['runs'][policy], patterns['runs'][policy])
        compare(dict(seed=seed, runs=runs), actual, f'{seed}/summary')
        print('Verified seed', seed, 'on 4096 scenes with 8 intact controls, 8 swaps,',
              '4 joint and 32 per-pattern loss partitions')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    verify(args.control, args.out)
