"""C55. Test two schedules for random inspection among C54's learning cells."""
import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch.nn.functional import normalize

from cell_curiosity import (BATCH, CHECKS, CLASSES, SEEDS, STEPS, WIDTH,
                            compare, dataset, experiment, metrics)

POLICIES = ('Random', 'Shared', 'Warmup', 'Periodic')
RANDOM_STEPS = dict(Random=64, Shared=0, Warmup=16, Periodic=16)
CONTROL = {
    'evidence': 'ecfd63ba749f7afa460e99c950840123a84e4a5af6c3b2f9f9085b0d7d1c4c52',
    'summary': 'd0464596c211e6dbdb3a0b4ec6b3aa26221d7d67f48d95b4340606ca496126a1',
}


def schedule(policy, step):
    if policy not in POLICIES or not 1 <= step <= STEPS:
        raise ValueError('Unknown policy or step')
    random = (policy == 'Random' or (policy == 'Warmup' and step <= 16)
              or (policy == 'Periodic' and step % 4 == 0))
    return 'Random' if random else 'Shared'


def random_overrides(policy, steps):
    """Compare with the guided choice in the same state on each scheduled random step."""
    changed = 0
    for step in steps:
        scores = torch.tensor(step['scores'], dtype=torch.float64)
        favorite = scores.mean(dim=0).argmax().item()
        random = schedule(policy, step['step']) == 'Random'
        assert step['shared'] and step['chosen'] == [0 if random else favorite]*2
        changed += random and favorite != 0
    return changed


def frozen_forecast(cells, field):
    """Read the final label distribution of each nearest prototype, with no update."""
    x = normalize(field, dim=1)
    predictions = []
    for state in cells:
        prototypes = torch.tensor(state['prototypes'], dtype=torch.float32)
        counts = torch.tensor(state['counts'], dtype=torch.float64)
        nearest = torch.softmax((x @ prototypes.T)/.3, dim=1).argmax(dim=1)
        votes = counts[nearest]
        predictions.append(votes / votes.sum(dim=1, keepdim=True))
    return torch.stack(predictions).mean(dim=0)


def coverage(policy, trace, report, x, y):
    """Post-run evaluation only. Include unseen classes and ties for minimum practice."""
    result = {}
    for t in CHECKS:
        key = str(t)
        steps = trace['steps'][:t]
        random = torch.tensor([schedule(policy, s['step']) == 'Random' for s in steps],
                              dtype=torch.bool)
        result[key] = []
        for side, cells in enumerate(trace['states'][key]):
            offered = y[:t*BATCH, side].reshape(t, BATCH)
            answers = torch.tensor([s['answers'][side] for s in steps], dtype=torch.long)
            if t:
                ids = [s['chosen'][side] for s in steps]
                assert torch.equal(offered[range(t), ids], answers)
            target = y[STEPS*BATCH:, side]
            field = x[STEPS*BATCH:, side*WIDTH:(side+1)*WIDTH]
            p = frozen_forecast(cells, field)
            assert metrics(p, target) == (report[key]['local_brier'][side],
                                          report[key]['local_accuracy'][side])
            correct = p.argmax(dim=1) == target
            by_class = []
            for label in range(CLASSES):
                seen = answers == label
                test = target == label
                by_class.append(dict(count=int(seen.sum()), random=int((seen & random).sum()),
                                     available=int((offered == label).any(dim=1).sum()),
                                     correct=int(correct[test].sum()), total=int(test.sum())))
            assert sum(c['count'] for c in by_class) == t
            if t == STEPS:
                assert sum(c['random'] for c in by_class) == RANDOM_STEPS[policy]
            result[key].append(by_class)
    return result


def least_practiced(rows):
    n = min(c['count'] for c in rows)
    return [i for i, c in enumerate(rows) if c['count'] == n]


def controls(folder):
    rows = {}
    for name, digest in CONTROL.items():
        blob = (folder/(name+'.json')).read_bytes()
        if sha256(blob).hexdigest() != digest:
            raise ValueError('Expected C54 '+name+' archive')
        rows[name] = {r['seed']: r['runs'] for r in json.loads(blob)}
    return rows


def validate(traces, reports, seed, baseline):
    for policy in ('Shared', 'Random'):
        assert traces[policy] == baseline['evidence'][seed][policy]
        assert reports[policy] == baseline['summary'][seed][policy]
    for policy, match, t in [('Warmup', 'Random', 16), ('Periodic', 'Shared', 3)]:
        assert traces[policy]['steps'][:t] == traces[match]['steps'][:t]
        for k in CHECKS:
            if k <= t:
                assert traces[policy]['states'][str(k)] == traces[match]['states'][str(k)]
                assert reports[policy][str(k)] == reports[match][str(k)]
    for policy in POLICIES:
        assert len(traces[policy]['steps']) == STEPS
        assert reports[policy]['64']['distinct'] == STEPS
        assert reports[policy]['64']['private'] == 0
    print(seed, 'C54 controls and matched prefixes exact')


def decisions(summary, patterns):
    for a, b in [('Warmup', 'Shared'), ('Periodic', 'Shared'), ('Warmup', 'Random'),
                 ('Periodic', 'Random'), ('Warmup', 'Periodic')]:
        print(a, 'minus', b, 'final Brier', compare(summary, a, b, (64,)))
    for row in patterns:
        runs = row['runs']
        for side in range(2):
            fixed = least_practiced(runs['Shared']['64'][side])
            print(row['seed'], ('left', 'right')[side], 'C54 Shared minima', fixed)
            for policy in POLICIES:
                group = runs[policy]['64'][side]
                print(policy, 'current minima', least_practiced(group),
                      'counts', [c['count'] for c in group],
                      'frozen errors', [c['total']-c['correct'] for c in group])
        if row['seed'] == 42:
            control = runs['Shared']['64'][1][0]
            for name in ('Warmup', 'Periodic'):
                test = runs[name]['64'][1][0]
                assert test['total'] == control['total']
                print(name, 'improved on 42 right 0',
                      test['count'] > control['count'] and test['correct'] > control['correct'])


@torch.no_grad()
def run(control, out):
    if not __debug__:
        raise RuntimeError('Enable assertions')
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print('torch', torch.__version__, 'CPU threads', torch.get_num_threads())
    baseline = controls(control)
    evidence, summary, patterns = [], [], []
    for seed in SEEDS:
        x, y = dataset(seed)
        traces, reports = {}, {}
        for policy in POLICIES:
            rule = partial(schedule, policy)
            traces[policy], reports[policy] = experiment(seed, rule, x, y)
            changed = random_overrides(policy, traces[policy]['steps'])
            print(seed, policy, 'random overrides', changed, 'of', RANDOM_STEPS[policy],
                  'final', reports[policy]['64'], flush=True)
        validate(traces, reports, seed, baseline)
        evidence.append(dict(seed=seed, runs=traces))
        summary.append(dict(seed=seed, runs=reports))
        by_policy = {p: coverage(p, traces[p], reports[p], x, y) for p in POLICIES}
        patterns.append(dict(seed=seed, runs=by_policy))
    decisions(summary, patterns)
    out.mkdir(parents=True, exist_ok=False)
    for name, data in [('evidence', evidence), ('summary', summary), ('coverage', patterns)]:
        (out/(name+'.json')).write_text(json.dumps(data, allow_nan=False,
                                                   indent=None if name == 'evidence' else 2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    run(**vars(parser.parse_args()))
