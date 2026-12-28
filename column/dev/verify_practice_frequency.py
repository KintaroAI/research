"""Read-only C57 reconstruction from pinned C55 snapshots and independently drawn scenes."""
import argparse
from itertools import permutations, product
from pathlib import Path

import torch

from verify_cell_curiosity import compare, metrics, scenes
from verify_prototype_swaps import C55, POLICIES, read_checked, read_summary


LABELS = range(4)
WRONG = {''.join(map(str, p)): list(p) for p in permutations(LABELS)
         if all(i != j for i, j in enumerate(p))}


def forecasts(field, cells, coverage, final):
    """Derive each cell's denominators locally. Coverage only checks the archived totals."""
    winners = []
    for cell in cells:
        w = torch.tensor(cell['prototypes'], dtype=torch.float32)
        winners.append(torch.softmax((field @ w.T) / .3, dim=1).argmax(1))
    observed = torch.tensor([c['counts'] for c in cells], dtype=torch.float64) - 1
    exposure = observed.sum(1)
    assert exposure.tolist() == [[r['count'] for r in coverage]] * 4
    total = observed.sum(2, keepdim=True)
    mixed = (observed > 0).sum(2) > 1

    def predict(evidence):
        torch.testing.assert_close(evidence.sum(2, keepdim=True), total, rtol=0, atol=1e-12)
        assert torch.equal(evidence[~mixed], observed[~mixed])
        tables = (evidence + 1) / (total + 4)
        votes = [tables[i, ids] for i, ids in enumerate(winners)]
        return torch.stack(votes).mean(0)

    predictions = {'Original': predict(observed)}
    if final:
        for name, order in {'Adjusted': list(LABELS), **WRONG}.items():
            weighted = observed / (exposure[:, order].unsqueeze(1) + 1)
            scaled = observed.clone()
            rows = weighted[mixed]
            scaled[mixed] = rows * (total[mixed] / rows.sum(1, keepdim=True))
            predictions[name] = predict(scaled)
    return predictions


def record(p, targets, before, original):
    """Tabulate the eight possible outcomes of the three matched predictions."""
    top, choice = p.max(1)
    ties = (p == top[:, None]).sum(1) > 1
    brier = 1 + p.square().sum(1) - 2 * p[range(len(targets)), targets]
    code = 4 * before.long() + 2 * original.long() + (choice == targets).long()
    counts = torch.bincount(code, minlength=8).tolist()
    return dict(total=len(targets), correct=sum(counts[1::2]), brier=brier.mean().item(),
                restored=counts[5], damaged=counts[2] + counts[6], retained=counts[3],
                lost=counts[4] + counts[6], gained=counts[1] + counts[3], ties=int(ties.sum()))


def pair(left, right):
    return (left[:, :, None] * right[:, None, :]).flatten(1)


def reconstruct(x, y, states, summary, coverage):
    result, sides, early = {}, [], []
    for side, name in enumerate(('left', 'right')):
        targets = y[:, side]
        hits = []
        for step in ('16', '64'):
            patterns = coverage[step][side]
            choices = forecasts(x[:, side], states[step][side], patterns, step == '64')
            intact = choices['Original']
            loss, accuracy = metrics(intact, targets)
            assert abs(loss - summary[step]['local_brier'][side]) <= 1e-12
            assert accuracy == summary[step]['local_accuracy'][side]
            correct = intact.argmax(1) == targets
            for label, expected in enumerate(patterns):
                mask = targets == label
                assert int(mask.sum()) == expected['total']
                assert int(correct[mask].sum()) == expected['correct']
            hits.append(correct)
            if step == '16':
                early.append(intact)
        sides.append(choices)
        result[name] = []
        for label in LABELS:
            mask = targets == label
            result[name].append({k: record(p[mask], targets[mask], hits[0][mask], hits[1][mask])
                                 for k, p in choices.items()})

    targets = y @ torch.tensor([4, 1])
    left, right = sides
    hits = []
    for step, p in [('16', pair(*early)), ('64', pair(left['Original'], right['Original']))]:
        loss, accuracy = metrics(p, targets)
        assert abs(loss - summary[step]['brier']) <= 1e-12
        assert accuracy == summary[step]['accuracy']
        hits.append(p.argmax(1) == targets)
    joint = {k: record(pair(left[k], right[k]), targets, *hits) for k in ('Original', 'Adjusted')}
    for a, b in product(WRONG, repeat=2):
        joint[f'{a}-{b}'] = record(pair(left[a], right[b]), targets, *hits)
    assert len(joint) == 83
    result['joint'] = joint
    return result


def verify(control, out):
    if not __debug__:
        raise RuntimeError('Enable assertions for verification')
    torch.set_num_threads(1)
    files = [read_checked(control, name, digest) for name, digest in C55.items()]
    saved = read_summary(out)
    print('Verified C55 evidence, summary and coverage hashes and C57 SHA256SUMS')
    for seed, trace, scores, patterns, actual in zip((42, 43), *files, saved, strict=True):
        assert trace['seed'] == scores['seed'] == patterns['seed'] == seed
        x, y = scenes(seed)
        runs = {}
        for policy in POLICIES:
            runs[policy] = reconstruct(x[512:], y[512:], trace['runs'][policy]['states'],
                                       scores['runs'][policy], patterns['runs'][policy])
        compare(dict(seed=seed, runs=runs), actual, f'{seed}/summary')
        print('Verified seed', seed, 'on 4096 scenes with 8 intact endpoints,',
              'fixed prototype totals, 332 joint and 352 per-pattern scores')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    verify(args.control, args.out)
