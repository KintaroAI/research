"""C59. Shift a fixed window of disagreement-guided choices on the C58 streams."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import torch

from cell_curiosity import BATCH, WIDTH, Group, joint, metrics
from live_practice import CHECKS, SEEDS, STEPS, stream
from prototype_swaps import assignments, read
from timing_page import page


POLICIES = ('Random', 'Periodic', 'Early', 'Late')
WINDOW = 64
BOUNDARY = STEPS - WINDOW
C58 = {
    '44-Random.json': '4551db6dc06eac71b0d2429bee5d0769ffd1d4fe9b3c97acf0242efd0caa9746',
    '44-Periodic.json': 'a5c4df636a63a5727280be44a81743f954c82d42e3d701b00d86f145109cf392',
    '45-Random.json': '0a16271b3fceb5337c901f20c3a4e337271bf4d860f07730c9ec6f8b35dda8a8',
    '45-Periodic.json': '248bb88e8546f66f7dc807fb233dbe20709da9ce380c4726526db3bcff10dfe2',
    'summary.json': '64dd4b6807a41f29744180a8e773f35db0626c40610997cc540f150797449ac7',
}


def guided(policy, step):
    if policy not in POLICIES or not 1 <= step <= STEPS:
        raise ValueError('Unknown policy or invalid step')
    active = (policy == 'Periodic' or (policy == 'Early' and step <= WINDOW)
              or (policy == 'Late' and step > BOUNDARY))
    return active and step % 4 != 0


def practice(groups, policy, step, inputs, reveal):
    fields = inputs.split(WIDTH, dim=1)
    views = [g.preview(x) for g, x in zip(groups, fields, strict=True)]
    scores = torch.stack([v.scores for v in views])
    chosen = int(scores.mean(0).argmax()) if guided(policy, step) else 0
    answers = [reveal(side, chosen) for side in range(2)]
    winners = [group.observe(fields[s][chosen], views[s].responses[:, chosen], answers[s])
               for s, group in enumerate(groups)]
    return dict(step=step, chosen=chosen, answers=answers, winners=winners, scores=scores.tolist())


@torch.no_grad()
def train(seed, policy):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    x, y = stream(seed)
    groups = [Group(), Group()]
    states, steps = {}, []
    for step in range(STEPS + 1):
        if step:
            start = (step - 1) * BATCH
            def reveal(side, index):
                return int(y[start + index, side])
            steps.append(practice(groups, policy, step, x[start:start+BATCH], reveal))
        if step in CHECKS or step == BOUNDARY:
            assert all(torch.all((g.counts - 1).sum((1, 2)) == step) for g in groups)
            states[str(step)] = [g.state() for g in groups]
            print(seed, policy, 'saved step', step, flush=True)
    return dict(seed=seed, policy=policy, steps=steps, states=states)


def frozen(groups, x, y, previous):
    """Read immutable snapshots. Keep joint hits for within-scene comparisons."""
    forecasts, practice, hits, totals = [], [], [], []
    for field, target, cells in zip(x.split(WIDTH, dim=1), y.T, groups, strict=True):
        p = read(assignments(field, cells), cells)
        forecasts.append(p)
        counts = torch.tensor([c['counts'] for c in cells], dtype=torch.long)
        observed = (counts - 1).sum(1)
        assert (observed == observed[0]).all()
        practice.append(observed[0].tolist())
        hits.append(torch.bincount(target[p.argmax(1) == target], minlength=4).tolist())
        totals.append(torch.bincount(target, minlength=4).tolist())
    pair = joint(*forecasts)
    target = 4 * y[:, 0] + y[:, 1]
    brier, _ = metrics(pair, target)
    correct = pair.argmax(1) == target
    if previous is None:
        previous = correct
    row = dict(brier=brier, correct=int(correct.sum()), lost=int((previous & ~correct).sum()),
               gained=int((correct & ~previous).sum()), practice=practice, hits=hits, totals=totals)
    return row, correct


def follow(early, random):
    """Follow both disjoint sets of one-sided successes at the switch."""
    start = str(WINDOW)
    first = {'Early': early[start] & ~random[start], 'Random': random[start] & ~early[start]}
    held = {k: v.clone() for k, v in first.items()}
    history = {}
    for key in early:
        if int(key) < WINDOW:
            continue
        a, b = early[key], random[key]
        history[key] = {}
        for policy, mask in first.items():
            held[policy] &= a if policy == 'Early' else b
            row = dict(both=int((mask & a & b).sum()), neither=int((mask & ~a & ~b).sum()),
                       early=int((mask & a & ~b).sum()), random=int((mask & ~a & b).sum()))
            assert sum(row.values()) == int(mask.sum())
            history[key][policy] = dict(**row, continuous=int(held[policy].sum()))
    return history


def check_controls(seed, traces, archive):
    for name in ('Random', 'Periodic'):
        control = archive[f'{seed}-{name}.json']
        trace = traces[name]
        assert len(trace['steps']) == STEPS
        for t, (new, old) in enumerate(zip(trace['steps'], control['steps'], strict=True), 1):
            assert new == {k: v for k, v in old.items() if k != 'adjusted'}, (seed, name, t)
        for k, state in control['states'].items():
            assert state == trace['states'][k], (seed, name, k)
    for name, base, n in [('Early', 'Periodic', WINDOW), ('Late', 'Random', BOUNDARY)]:
        assert traces[name]['steps'][:n] == traces[base]['steps'][:n]
        for key, state in traces[name]['states'].items():
            if int(key) <= n:
                assert state == traces[base]['states'][key]
    assert all(step['chosen'] == 0 for step in traces['Early']['steps'][WINDOW:])


def summarize(seed, traces, archive, baseline):
    check_controls(seed, traces, archive)
    assert baseline['seed'] == seed
    x, y = (part[STEPS*BATCH:] for part in stream(seed))
    runs, masks = {}, {}
    for name, trace in traces.items():
        runs[name], masks[name] = {}, {}
        previous = None
        for step in CHECKS:
            key = str(step)
            row, previous = frozen(trace['states'][key], x, y, previous)
            assert all(sum(counts) == step for counts in row['practice'])
            if name in ('Random', 'Periodic'):
                assert row == baseline['runs'][name][key]['Original'], (seed, name, step)
            masks[name][key] = previous
            steps = trace['steps'][:step]
            runs[name][key] = dict(**row, guided=sum(guided(name, r['step']) for r in steps),
                                   changed=sum(r['chosen'] != 0 for r in steps),
                                   won=int((previous & ~masks['Random'][key]).sum()),
                                   missed=int((~previous & masks['Random'][key]).sum()))
            print(seed, name, step, row['correct'], f"{row['brier']:.6f}")
    return dict(seed=seed, runs=runs, cohorts=follow(masks['Early'], masks['Random']))


def verdict(data):
    rows = [d['runs'] for d in data]
    def leads(r, t):
        return r['Early'][str(t)]['correct'] > r['Random'][str(t)]['correct']
    assert all(leads(r, WINDOW) for r in rows)
    final = [{name: run[str(STEPS)] for name, run in r.items()} for r in rows]
    pairs = [(r['Early'], r['Random']) for r in final]
    if all(a['changed'] and a['correct'] >= b['correct'] and a['brier'] <= b['brier']
           for a, b in pairs):
        match = 'match'
    elif all(a['correct'] < b['correct'] for a, b in pairs) or all(
            a['brier'] > b['brier'] for a, b in pairs):
        match = 'cost'
    else:
        match = 'inconclusive'
    sustained = all(leads(r, t) for r in rows for t in CHECKS if t >= WINDOW)
    prefer = all(r['Early']['brier'] < r['Late']['brier']
                 and r['Early']['correct'] >= r['Late']['correct'] for r in final)
    return dict(match=match, sustained=sustained, prefer_early=prefer)


def run(control, out):
    if not __debug__:
        raise RuntimeError('Enable assertions')
    torch.set_num_threads(1)
    archive = {}
    for name, digest in C58.items():
        raw = (control / name).read_bytes()
        assert sha256(raw).hexdigest() == digest, name
        archive[name] = json.loads(raw)
    out.mkdir(parents=True, exist_ok=False)
    data, files = [], []
    with ProcessPoolExecutor(max_workers=8) as pool:
        jobs = {(s, p): pool.submit(train, s, p) for s, p in product(SEEDS, POLICIES)}
        for seed, baseline in zip(SEEDS, archive['summary.json'], strict=True):
            traces = {p: jobs[seed, p].result() for p in POLICIES}
            data.append(summarize(seed, traces, archive, baseline))
            for policy, trace in traces.items():
                path = out / f'{seed}-{policy}.json'
                path.write_text(json.dumps(trace, allow_nan=False, separators=(',', ':')) + '\n')
                files.append(path)
    result = dict(seeds=data, decision=verdict(data))
    print('Decision', result['decision'])
    summary, viewer = out / 'summary.json', out / 'comparison.html'
    summary.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    viewer.write_text(page(result))
    with (out / 'SHA256SUMS').open('x') as manifest:
        for path in files + [summary, viewer]:
            print(sha256(path.read_bytes()).hexdigest(), ' ' + path.name, file=manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    run(**vars(parser.parse_args()))
