"""Read-only C55 audit using C54's independent simulator and archived controls."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from verify_cell_curiosity import CHECKPOINTS, Cell, compare, evaluate, forecast, practice, scenes


C54 = {
    'evidence.json': 'ecfd63ba749f7afa460e99c950840123a84e4a5af6c3b2f9f9085b0d7d1c4c52',
    'summary.json': 'd0464596c211e6dbdb3a0b4ec6b3aa26221d7d67f48d95b4340606ca496126a1',
}
RANDOM_STEPS = {
    'Random': range(1, 65),
    'Shared': (),
    'Warmup': range(1, 17),
    'Periodic': range(4, 65, 4),
}


def check_files(control, out):
    for name, digest in C54.items():
        assert sha256((control / name).read_bytes()).hexdigest() == digest, ('C54', name)
    print('C54 control archives match the pinned evidence and summary digests')
    manifest = out / 'SHA256SUMS'
    if manifest.exists():
        pending = {'evidence.json', 'summary.json', 'coverage.json', 'comparison.html'}
        for line in manifest.read_text().splitlines():
            digest, name = line.split()
            pending.remove(name)
            assert sha256((out / name).read_bytes()).hexdigest() == digest, name
        assert not pending, pending
        print('Verified all three JSON files and viewer against SHA256SUMS')


def coverage(groups, x, y, history, schedule):
    """Only this retrospective count uses labels of unselected candidates."""
    rows = []
    for side, group in enumerate(groups):
        offered = y[:8*len(history), side].reshape(len(history), 8)
        answers = [r['answers'][side] for r in history]
        random = [r['answers'][side] for r in history if r['step'] in schedule]
        votes, _ = forecast(group, x[512:, side])
        targets = y[512:, side]
        correct = votes.mean(dim=0).argmax(dim=1) == targets
        rows.append([dict(count=answers.count(k), random=random.count(k),
                          available=int((offered == k).any(dim=1).sum()),
                          correct=int(correct[targets == k].sum()), total=int((targets == k).sum()))
                     for k in range(4)])
    return rows


def replay(seed, policy, x, y):
    gen = torch.Generator().manual_seed(seed)
    groups = [[Cell(gen) for _ in range(4)] for _ in range(2)]
    schedule = RANDOM_STEPS[policy]
    history, states, tests, counts = [], {}, {}, {}
    changed = []
    for step in range(65):
        if step:
            batch = slice(8*(step-1), 8*step)
            rule = 'Random' if step in schedule else 'Shared'
            row = practice(groups, x[batch], y[batch], rule, step)
            history.append(row)
            # This counterfactual uses the learner's current scores, even on Random steps.
            joint = [a+b for a, b in zip(*row['scores'], strict=True)]
            favorite = joint.index(max(joint))
            if step == 1:
                assert joint == [0.0]*8
            if row['chosen'] != [favorite, favorite]:
                assert step in schedule and row['chosen'] == [0, 0]
                changed.append(step)
        if step in CHECKPOINTS:
            key = str(step)
            states[key] = [[{k: v.tolist() for k, v in vars(cell).items()} for cell in group]
                           for group in groups]
            tests[key] = evaluate(groups, x[512:], y[512:], history)
            counts[key] = coverage(groups, x, y, history, schedule)
            assert tests[key]['distinct'] == step and not tests[key]['private']
            for side in counts[key]:
                assert sum(r['count'] for r in side) == step
                assert sum(r['random'] for r in side) == sum(i <= step for i in schedule)
    print(seed, policy, 'scheduled', len(schedule), 'joint overrides', len(changed), changed)
    return dict(steps=history, states=states), tests, counts


def check_prefixes(seed, traces, tests, counts):
    for arm, base, n in [('Warmup', 'Random', 16), ('Periodic', 'Shared', 3)]:
        assert traces[arm]['steps'][:n] == traces[base]['steps'][:n], (seed, arm)
        for key in map(str, CHECKPOINTS):
            if int(key) <= n:
                assert traces[arm]['states'][key] == traces[base]['states'][key], (seed, arm, key)
                for data in tests, counts:
                    assert data[arm][key] == data[base][key], (seed, arm, key)


def report_patterns(seed, counts, c54):
    for side, field in enumerate(('left', 'right')):
        answers = [step['answers'][side] for step in c54['Shared']['steps']]
        practice_counts = [answers.count(k) for k in range(4)]
        fixed = [k for k, n in enumerate(practice_counts) if n == min(practice_counts)]
        print(seed, field, 'C54 Shared minimum', fixed)
        for policy in RANDOM_STEPS:
            rows = counts[policy]['64'][side]
            minimum = min(r['count'] for r in rows)
            least = [k for k, r in enumerate(rows) if r['count'] == minimum]
            worst = min(r['correct']/r['total'] for r in rows)
            print(policy, 'minimum', minimum, 'on', least, 'worst accuracy', worst,
                  'unpracticed', [k for k, r in enumerate(rows) if not r['count']],
                  'unrecognized', [k for k, r in enumerate(rows) if not r['correct']])
            for k, row in enumerate(rows):
                print(' ', k, 'practice', row['count'], 'random', row['random'],
                      'available', row['available'], 'correct', row['correct'], 'of', row['total'],
                      'errors', row['total'] - row['correct'])
            if seed == 42 and side == 1 and policy != 'Shared':
                ref = counts['Shared']['64'][side][0]
                assert fixed == [0] and rows[0]['total'] == ref['total']
                improved = rows[0]['count'] > ref['count'] and rows[0]['correct'] > ref['correct']
                print('  right pattern 0 improved over Shared:', improved)


def contrasts(reports):
    for a, b in [('Warmup', 'Shared'), ('Periodic', 'Shared'), ('Warmup', 'Random'),
                 ('Periodic', 'Random'), ('Warmup', 'Periodic')]:
        delta = [r[a]['64']['brier'] - r[b]['64']['brier'] for r in reports]
        verdict = 'gain' if max(delta) < 0 else 'harm' if min(delta) > 0 else 'inconclusive'
        print(a, 'minus', b, 'Brier at 64 on seeds 42 and 43', delta, verdict)


def verify(control, out):
    if not __debug__:
        raise RuntimeError('Enable assertions for verification')
    torch.set_num_threads(1)
    check_files(control, out)
    files = [json.loads((folder / name).read_bytes()) for folder in (control, out)
             for name in ('evidence.json', 'summary.json')]
    files.append(json.loads((out / 'coverage.json').read_bytes()))
    reports = []
    for seed, old, baseline, evidence, summary, patterns in zip((42, 43), *files, strict=True):
        assert old['seed'] == baseline['seed'] == seed
        for policy in ('Random', 'Shared'):
            assert old['runs'][policy] == evidence['runs'][policy], (seed, policy, 'C54 trace')
            assert baseline['runs'][policy] == summary['runs'][policy], (seed, policy, 'C54 scores')
        x, y = scenes(seed)
        traces, tests, counts = {}, {}, {}
        for policy in RANDOM_STEPS:
            traces[policy], tests[policy], counts[policy] = replay(seed, policy, x, y)
        compare(dict(seed=seed, runs=traces), evidence, f'{seed}/evidence')
        # Even a sub-tolerance change in a tied score could flip a counterfactual override.
        assert traces == evidence['runs'], (seed, 'expected exact traces and states')
        compare(dict(seed=seed, runs=tests), summary, f'{seed}/summary')
        compare(dict(seed=seed, runs=counts), patterns, f'{seed}/coverage')
        check_prefixes(seed, evidence['runs'], summary['runs'], patterns['runs'])
        print('Verified seed', seed, 'with 256 decisions, 2048 cell updates, 24 frozen tests,',
              '192 class records and 64 requests / 128 local labels per policy')
        report_patterns(seed, counts, old['runs'])
        reports.append(tests)
    contrasts(reports)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    verify(args.control, args.out)
