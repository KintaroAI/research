"""F121. Allocate one update after a completed passage with a fixed spelling repair."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
from multiprocessing import get_context
from pathlib import Path
from random import Random
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from flexible_routing import predict
import shift_text
from slow_return import slow_optimizer
from third_branch import model_state
import tiny_experts as te
from verify_protect import fingerprint, load

STEPS = 12288
MIXED = 8192
CHECKS = (0, 256, 2048, MIXED, STEPS)
ORDERS = ('SG', 'GS')
ARMS = ('Hard', 'Winner', 'Lag', 'Single')
DEV = Path(__file__).resolve().parent
SYMBOLS = np.array([32]+list(range(97, 123)))
LOG = np.log(2.)


def read(path):
    return json.loads(path.read_text())


def save(path, item):
    path.write_text(json.dumps(item, indent=2, allow_nan=False)+'\n')


def fragments(row):
    return (row[j:j+48] for j in range(82))


def mask():
    flags = np.zeros(STEPS, bool)
    flags[Random(1212701).sample(range(MIXED), 2048)] = True
    return flags


def data(base, previous):
    """Construct all input arrays before updates, keeping event labels out of the fit."""
    f = shift_text.render(base)
    swap = np.arange(256, dtype=np.uint8)
    swap[114], swap[115] = 115, 114
    f['Mixed'] = swap[f['Reverse']]
    h = shift_text.TRAIN+shift_text.held_indices()
    probes = np.vstack((f['rs'][h], f['Mixed'][h]))
    with np.load(base/'data.npz') as hist:
        reserved = [hist['test'], hist['train'][:32768]]
    used = np.load(previous/'material.npy')
    meta = read(previous/'summary.json')['data']
    assert te.digest(used.tobytes()) == meta['sha256']
    reserved += [used.reshape(-1, 129)] + [u[h] for u in f.values()]
    exclude = set()
    for batch in reserved:
        for row in batch:
            exclude.update(fragments(row.tobytes()))
    accepted, skipped, rows = [], [], []
    reverse = mask()
    for j in range(max(meta['indices'])+1, shift_text.TRAIN):
        current = set()
        for k in ('Plain', 'rs', 'Reverse', 'Mixed'):
            current.update(fragments(f[k][j].tobytes()))
        if not current.isdisjoint(exclude):
            skipped.append(j)
            continue
        exclude.update(current)
        rows.append(f['Mixed' if reverse[len(accepted)] else 'rs'][j])
        accepted.append(j)
        if len(accepted) == STEPS:
            break
    assert len(accepted) == STEPS
    arrays = dict(train=np.stack(rows), tests=probes, reverse=reverse)
    return arrays, dict(indices=accepted, omitted=skipped,
                        sha256={k: te.digest(v.tobytes()) for k, v in arrays.items()})


def setup(previous, order):
    reference = np.load(previous/(order+'-0')/'before.npy')
    assert reference.shape == (256,) and np.isfinite(reference).all()
    record = next(x for x in read(previous/'summary.json')['records']
                  if x['window'] == 0 and x['order'] == order)['cases']['Partial']
    lock, decision = record['lock'], record['decision']
    assert lock['accepted'] and decision['choices']['Gain'] and not decision['choices']['Residual']
    p = lock['permutation']
    assert sorted(p) == list(range(27)) and all(p[p[i]] == i for i in range(27))
    lookup = np.arange(256)
    lookup[SYMBOLS] = SYMBOLS[p]
    return float(reference.mean()+3*reference.std(ddof=1)), p, lookup


def restore(initial, copies):
    saved, nets, opts, clocks = initial[0], [], [], []
    for _ in range(copies):
        model = te.Model(200, 0, 2701)
        model.load_state_dict(saved['model'])
        opt = slow_optimizer(model)
        opt.load_state_dict(deepcopy(saved['opt']))
        nets.append(model)
        opts.append(opt)
        clocks.append(saved['step'])
    assert fingerprint(model_state(nets, opts, clocks)) == fingerprint(initial*copies)
    return nets, opts, clocks


def choose(arm, costs, threshold, last):
    if arm == 'Single':
        return 0
    if arm == 'Hard':
        return int(costs[32:, 0].mean(dtype=float)/LOG > threshold)
    if arm == 'Lag':
        assert last in (0, 1)
        return int(last)
    assert arm == 'Winner'
    return int(costs[:, 1].sum(dtype=float) < costs[:, 0].sum(dtype=float))


def step(learner, row, arm, threshold, last):
    """Choose the gradient only after scoring both readers on the observed targets."""
    nets, opts, clocks = learner
    for opt in opts:
        opt.zero_grad(set_to_none=True)
    forecasts = [predict(net.train(), row[None])[0] for net in nets]
    raw = torch.stack([f.detach() for f in forecasts], dim=1).numpy()
    assert np.isfinite(raw).all()
    k = choose(arm, raw, threshold, last)
    forecasts[k].mean().backward()
    torch.nn.utils.clip_grad_norm_(nets[k].parameters(), 1., error_if_nonfinite=True)
    for group in opts[k].param_groups:
        group['lr'] = .001
    opts[k].step()  # F101's pre-hook sets the effective step to .0001.
    assert opts[k].param_groups[0]['lr'] == 1e-4
    clocks[k] += 1
    return raw, k


@torch.no_grad()
def probe(nets, rows):
    scores = torch.cat([torch.stack([predict(m.eval(), b) for m in nets], dim=-1)
                        for b in rows.split(32)]).numpy()
    assert np.isfinite(scores).all()
    return scores


def run(root, single, previous, order, arm, source):
    te.configure()
    torch.set_num_threads(1)
    threshold, p, lookup = setup(previous, order)
    origin = single/order/'32768'
    initial = load(origin/'Most.pt')
    assert fingerprint(initial) == read(origin/'state.json')['arms']['Most']['fingerprints']
    copies = 1 if arm == 'Single' else 2
    learner = restore(initial, copies)
    folder = root/order/(arm+'.writing')
    folder.mkdir(parents=True)
    with np.load(root/'data.npz') as z:
        train, tests = (torch.tensor(lookup[z[k]], dtype=torch.long) for k in ('train', 'tests'))
    other = np.load(root/order/'Hard'/'choices.npy') if arm == 'Lag' else None
    raw = np.empty((STEPS,128,copies), dtype=np.float32)
    selections = np.empty(STEPS, dtype=np.uint8)
    stamps = {}
    start = monotonic()

    def checkpoint(n):
        state = model_state(*learner)
        stamps[str(n)] = fingerprint(state)
        assert learner[2] == [initial[0]['step']+int((selections[:n] == k).sum()) for k in range(copies)]
        torch.save(state, folder/f'{n:05}.pt')
        np.save(folder/f'test_{n:05}.npy', probe(learner[0], tests))
        assert stamps[str(n)] == fingerprint(model_state(*learner))
        print(order, arm, n, int(selections[:n].sum()), round(monotonic()-start, 1), flush=True)

    checkpoint(0)
    for i, row in enumerate(train):
        prior = int(other[i-1]) if i and other is not None else 0
        raw[i], selections[i] = step(learner, row, arm, threshold, prior)
        if i+1 in CHECKS:
            checkpoint(i+1)
    np.save(folder/'online.npy', raw)
    np.save(folder/'choices.npy', selections)
    save(folder/'state.json', dict(order=order, arm=arm, threshold=threshold, permutation=p,
         fingerprints=stamps, source=source, torch=str(torch.__version__)))
    folder.rename(root/order/arm)
    return order, arm


def main(base, single, previous, root):
    if not __debug__ or torch.cuda.is_available():
        raise RuntimeError('Require assertions and CPU only')
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=DEV, text=True).strip()
    arrays, info = data(base, previous)
    root.mkdir(parents=True, exist_ok=False)
    np.savez(root/'data.npz', **arrays)
    save(root/'data.json', info)
    print('Omitted', len(info['omitted']), 'rows', flush=True)
    # The lagged control starts only after its reference has been fully recorded.
    with ProcessPoolExecutor(max_workers=6, mp_context=get_context('spawn')) as pool:
        def send(order, arm):
            return pool.submit(run, root, single, previous, order, arm, source)
        initial = [send(o, a) for o in ORDERS for a in ARMS if a != 'Lag']
        controls = []
        for task in as_completed(initial):
            order, arm = task.result()
            if arm == 'Hard':
                controls.append(send(order, 'Lag'))
        for task in controls:
            task.result()


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
