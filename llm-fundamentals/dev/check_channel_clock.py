"""F173. Check observed block clocks and fresh runs against the two F166 Dense clocks.

Final scores can be recomputed. Elapsed time and earlier validation points
are records, checked against the policy and the saved draw and update traces.
"""
import math
from pathlib import Path
import sys

import numpy as np
import torch

import check_channel_stories as old
from check_channel_budget import prior_results
from crossed_graph import digest, write
from normalized_cost import device, signature


WIDTH = 2048
JOBS = (('Cycle', 1461), ('Butterfly', 1461), ('Butterfly', 1462), ('Cycle', 1462))
STEPS = (500, 1000, *range(2000, 100001, 2000))
MAX_SEC = 55 * 60
TOL = .001


def sources():
    names = ('channel_clock', 'check_channel_budget')
    return old.sources() | {n: digest(old.HERE/(n+'.py')) for n in names}


def draws(seed, archived):
    """Check all possible prefixes against the no-replacement policy."""
    rng = torch.Generator().manual_seed(seed)
    idx = torch.randperm(3200000, generator=rng)[:400000].view(100000, 4)
    assert idx.unique().numel() == 400000 and 0 <= idx.min() <= idx.max() < 3200000
    assert signature(idx[:20000]) == archived
    return idx


def identity(out, cache, prior, base):
    from channel_clock import admitted
    info = old.read(out/'setup.json')
    admitted(info, cache, prior, base)
    origin, ident = old.identity(base, cache, prior)
    summary = old.read(base/'verified.json')
    assert all(summary[k] == v for k, v in ident.items())
    assert info['bigram'] == origin['bigram'] == summary['bigram']
    assert summary['held_targets'] == old.TARGETS
    assert summary['verifications']['2048'] == digest(base/'2048'/'verified.json')
    group = prior_results(base, WIDTH, ident, origin)
    assert group == summary['widths']['2048'] and group['complete'] and group['dense_ok']
    assert info['device'] == group['device'] and info['device']['name'] == 'NVIDIA GeForce RTX 4090'
    indices = {}
    for seed in old.SEEDS:
        dense = group['fits'][f'Dense-{seed}']
        assert info['budgets'][str(seed)] == dense['seconds']
        indices[seed] = draws(seed, dense['draws'])
        assert signature(indices[seed]) == info['draws'][str(seed)]
    evidence = dict(setup=digest(out/'setup.json'), prior=digest(base/'verified.json'),
                    verifier=digest(Path(__file__)), source=sources(), manifest=ident['manifest'])
    return info, evidence, group['fits'], indices


def clock(row, rates):
    """Reconstruct every block boundary and learning rate from earlier observations."""
    budget = row['budget']
    assert 0 < budget < math.inf and type(row['step']) is int
    assert rates.shape == (row['step'],) and rates.dtype == np.float32
    step, seconds = 0, 0.
    checkpoints = {0: 0.}
    for block in row['blocks']:
        assert seconds < budget and step < STEPS[-1], 'continued past the terminal block'
        expected = next(s for s in STEPS if s > step)
        if step:
            room = .9*(budget-seconds)*step/seconds
            expected = min(expected, step + max(1, math.floor(room)))
        end, measured = block['step'], block['seconds']
        assert type(end) is int and end == expected, (step, end, expected)
        assert type(measured) in (float, int) and seconds < measured < math.inf
        expected_rates = []
        for n in range(step+1, end+1):
            fraction = min(1., n*seconds/step/budget) if step else 0.
            if fraction <= .7:
                value = .0003*min(1., n/1000)
            else:
                value = .00003+.000135*(1+math.cos(math.pi*(fraction-.7)/.3))
            expected_rates.append(value)
        assert np.array_equal(rates[step:end], np.asarray(expected_rates, dtype=np.float32)), (step, end)
        step, seconds = end, measured
        if step in STEPS:
            checkpoints[step] = seconds
    assert row['step'] == step
    checkpoints[step] = seconds
    return checkpoints


def history(row, checkpoints, bigram):
    """Require all regular measurements and the first applicable stopping reason."""
    status = row['status']
    points = list(checkpoints.items())
    step, elapsed = points[-1]
    if status == 'nonfinite':
        points.pop()
    assert [(p['step'], p['seconds']) for p in row['history']] == points
    best, bad, reason = math.inf, 0, None
    for p in row['history']:
        assert reason is None, 'continued past a failed validation'
        old.check_score(p, old.TARGETS['validation'])
        loss = p['bpb']
        bad = bad+1 if p['step'] > 2000 and loss > best+.5 else 0
        best = min(best, loss)
        if p['step'] == 6000 and loss > bigram:
            reason = 'bigram'
        elif bad == 2:
            reason = 'regression'
    if reason:
        assert status == reason and row['history'][-1]['step'] == step
    elif status != 'nonfinite':
        assert elapsed >= row['budget'] or step == STEPS[-1]
        assert status == ('complete' if matched(elapsed, row['budget']) else 'unmatched')
    assert (row['report'] is not None) == (status == 'complete')
    if status == 'complete':
        old.check_score(row['report'], old.TARGETS['report'])


def matched(elapsed, budget):
    return budget <= elapsed <= budget*(1+TOL)


def common_trace(before, after, rates):
    """Compare loss and gradient norm before F166's cosine decay, with no decision gate."""
    n = min(14000, len(after))
    warm = np.minimum(1., np.arange(1, n+1)/1000)*.0003
    shifted = np.flatnonzero(warm.astype(np.float32) != rates[:n])
    end = int(shifted[0]) if shifted.size else n
    different = np.flatnonzero((before[:end] != after[:end]).any(axis=1))
    return dict(compared=end, equal_rows=end-len(different),
                first_change=int(different[0])+1 if different.size else None)


def check_record(out, label, row, info, evidence, archived, idx):
    assert all(row[k] == archived[k] for k in ('arm', 'seed', 'width', 'initial', 'parameters'))
    assert row['setup'] == evidence['setup'] and row['device'] == info['device']
    assert row['budget'] == info['budgets'][str(row['seed'])]
    assert row['draws'] == signature(idx) and row['used_draws'] == signature(idx[:row['step']])
    rates = np.load(out/(label+'-rates.npy'), allow_pickle=False)
    assert row['rates'] == signature(torch.from_numpy(rates))
    checkpoints = clock(row, rates)
    history(row, checkpoints, info['bigram'])
    return checkpoints[row['step']], rates


def reload(folder, label, row, data):
    path, bad_meter = old.artifacts(folder, label, row)
    audit = old.reload_fit(path, row, data, bad_meter)
    record = digest(folder/(label+'.json'))
    audit.update(record=record, checkpoint=row['checkpoint'], meter=row['meter'], initial=row['initial'])
    fit = old.checked_fit(row, audit, record, bad_meter)
    print(label, fit['status'], 'FP64', fit['fp64'], 'max score delta', fit['max_gap'])
    return fit


def summarize(fits, archived):
    """A missing, stopped or mistimed fit invalidates its paired comparison."""
    missing = [f'{a}-{s}' for a, s in JOBS if f'{a}-{s}' not in fits]
    total = sum(f['seconds'] for f in fits.values() if f['arm'] != 'Dense')
    for label, f in fits.items():
        ref = archived[label]
        sec = f['seconds']
        budget = archived[f"Dense-{f['seed']}"]['seconds']
        rate = f['step']/sec if sec > 0 else 0.
        f.update(budget=budget, time_delta=sec-budget, time_match=matched(sec, budget),
                 error25=next((p for p in f['history'] if p['accuracy'] >= .75), None),
                 update_rate_ratio=rate/(ref['step']/ref['seconds']),
                 old_20k={k: ref[k] for k in ('seconds', 'step', 'report')})
    contrasts = {}
    for arm in ('Cycle', 'Butterfly'):
        group = [fits.get(f'{a}-{s}') for a in (arm, 'Dense') for s in old.SEEDS]
        eligible = total <= MAX_SEC and all(f and f['status'] == 'complete' and f['time_match']
                                            for f in group)
        result = old.compare_fits(fits, arm, 'Dense', .05, eligible)
        if not eligible:
            result['verdict'] = 'inconclusive'
        result['lower_loss'] = eligible and all(g < 0 for g in result['gaps'])
        contrasts[arm] = result
    complete = not missing and total <= MAX_SEC and all(
        f['status'] == 'complete' and f['time_match'] for f in fits.values())
    return dict(fits=fits, missing=missing, complete=complete, training_seconds=total,
                contrasts=contrasts)


def verify(out, cache, prior, base):
    info, evidence, archived, indices = identity(out, cache, prior, base)
    assert device(info['device']['name']) == info['device']
    held = old.open_inputs(cache, info['bigram'])
    data = {k: (x.cuda(), y.cuda()) for k, (x, y) in held.items()}
    fits = {}
    for seed in old.SEEDS:
        label = f'Dense-{seed}'
        folder = base/'2048'
        row = old.read(folder/(label+'.json'))
        fit = reload(folder, label, row, data)
        assert fit['record'] == archived[label]['record']
        old.compare(fit['report'], archived[label]['report'], 'report')
        fits[label] = dict(**fit, blocks=[])
    for arm, seed in JOBS:
        label = f'{arm}-{seed}'
        path = out/(label+'.json')
        if not path.is_file():
            continue
        row = old.read(path)
        seconds, rates = check_record(out, label, row, info, evidence, archived[label], indices[seed])
        fit = reload(out, label, row, data)
        before = np.load(base/'2048'/(label+'.npy'), allow_pickle=False)
        after = np.load(out/(label+'.npy'), allow_pickle=False)
        # The final failed block may lack a validation point. Always charge its time.
        fit.update(seconds=seconds, blocks=row['blocks'], used_draws=row['used_draws'],
                   trace_14k=common_trace(before, after, rates))
        fits[label] = fit
    old.paired_starts(fits)
    assert evidence['source'] == sources() and evidence['setup'] == digest(out/'setup.json')
    result = dict(**evidence, width=WIDTH, device=info['device'], bigram=info['bigram'],
                  held_targets=old.TARGETS, **summarize(fits, archived))
    print(result['contrasts'])
    write(out/'verified.json', result)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('F173 checks require Python assertions enabled')
    torch.set_num_threads(2)
    verify(*map(Path, sys.argv[1:]))
