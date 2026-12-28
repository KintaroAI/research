"""F107. Conditional prefix competition followed by one full winner update."""
from pathlib import Path
import json
import subprocess
import sys
import time

import numpy as np
import torch

import flexible_routing as fr
from frozen_tree import POINTS, eb, inspect, te
from learning_text import FIXED, check

ARMS = ('Free', 'Table', 'Lag')
P = fr.P
BLOCK = 128


def choose_pair(arm, prefix, selector, last):
    """Return the eligible indices and the flag to pass on to the next row."""
    if arm == 'Free':
        return range(4), False
    table, limit = selector
    values = fr.table_cost(table, prefix[None])[0]
    close = abs(values[0]-values[1]) <= limit
    expand = close if arm == 'Table' else last
    start = 2*int(values.argmin())
    return (range(4) if expand else range(start, start+2)), close


@torch.no_grad()
def compete(nets, row, eligible):
    assert row.shape == (P+1,)
    # A sentinel marks an unrequested prediction. Only eligible models run.
    errors = np.full((4, P), np.inf, np.float32)
    active = torch.stack([fr.predict(nets[i].train(), row[None])[0] for i in eligible])
    raw = active.cpu().numpy()
    assert np.isfinite(raw).all()
    errors[list(eligible)] = raw
    return int(errors.sum(1, dtype=np.float64).argmin()), errors


def update(models, winner, row):
    nets, opts, steps = models
    net, opt = nets[winner], opts[winner]
    for group in opt.param_groups:
        group['lr'] = .001  # F101 pre-hook scales this by 0.1.
    opt.zero_grad(set_to_none=True)
    losses = fr.predict(net.train(), row[None])[0]
    observed = losses.detach().cpu().numpy()
    assert np.isfinite(observed).all()
    losses.mean().backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    steps[winner] += 1
    eb.cold.rate(opt, steps[winner])
    return observed


def load(tree, fixed, order):
    check(tree, fr.MANIFEST, ['data.npz', order+'/summary.json', order+'/tree.pt',
                              order+'/frozen.npz'])
    check(fixed, FIXED, [order+'.npz'])
    parent = json.loads((tree/order/'summary.json').read_text())['arms']['tree']['4096']
    state = torch.load(tree/order/'tree.pt', map_location='cpu', weights_only=True)
    table, limits = fr.calibrate(tree, order)
    with np.load(fixed/(order+'.npz')) as f:
        for key, value in zip(('bi', 'tri', 'cutoffs'), [*table, limits]):
            np.testing.assert_array_equal(value, f[key], strict=True)
        reference = f['frozen'][-512:]
        baseline = f['tree'][-512:]
    for array in table:
        array.setflags(write=False)
    return state, parent, (table, limits[0, 0]), reference, baseline


def record(models, test, history, initial):
    counts = np.bincount(history['winner'], minlength=4)
    np.testing.assert_array_equal(models[2], initial['steps'] + counts)
    before = eb.fingerprints(models)
    scores = inspect(models[0], test)
    assert scores.shape == (2560, 128, 4) and eb.fingerprints(models) == before
    history['test'].append(scores)
    return before


def fit(out, tree, fixed, order, samples, test, provenance):
    folder = out/order
    folder.mkdir()
    state, initial, selector, reference, baseline = load(tree, fixed, order)
    nets = {arm:eb.returns.restore(state, eb.SEED) for arm in ARMS}
    logs = {arm:dict(winner=[], prefix=[], loss=[], test=[]) for arm in ARMS}
    reports = {arm:dict(block_seconds=[], checkpoints={}) for arm in ARMS}
    last = {arm:False for arm in ARMS}
    train = torch.tensor(samples, device='cuda', dtype=torch.long)

    def probe(step):
        for arm in ARMS:
            history = logs[arm]
            stamp = record(nets[arm], test, history, initial)
            if not step:
                assert stamp == initial
                old = history['test'][0][-512:]
                np.testing.assert_allclose(old.mean(1, dtype=np.float64),
                                           baseline.mean(1, dtype=np.float64), atol=.000005, rtol=0)
                np.testing.assert_array_equal(history['test'][0], logs['Free']['test'][0])
            reports[arm]['checkpoints'][str(step)] = stamp
            print(order, arm, step, 'updates', np.bincount(history['winner'], minlength=4),
                  'seconds', round(sum(reports[arm]['block_seconds']), 2))

    probe(0)
    for block, start in enumerate(range(0, len(train), BLOCK)):
        for j in range(len(ARMS)):
            arm = ARMS[(block+j) % len(ARMS)]
            log = logs[arm]
            torch.cuda.synchronize()
            began = time.perf_counter()
            for i in range(start, start+BLOCK):
                candidates, last[arm] = choose_pair(arm, samples[i, :P+1], selector, last[arm])
                winner, cost = compete(nets[arm][0], train[i, :P+1], candidates)
                loss = update(nets[arm], winner, train[i])
                log['winner'].append(winner)
                log['prefix'].append(cost)
                log['loss'].append(loss)
            torch.cuda.synchronize()
            reports[arm]['block_seconds'].append(time.perf_counter()-began)
        if start+BLOCK in POINTS:
            probe(start+BLOCK)

    info = dict(**provenance, order=order, arms=reports, table_bytes=sum(a.nbytes for a in selector[0]),
                cutoff=selector[1], checkpoints=POINTS)
    np.savez(folder/'reference.npz', frozen=reference,
             train=fr.table_cost(selector[0], samples[:, :P+1]),
             test=fr.table_cost(selector[0], test[:, :P+1].cpu().numpy()))
    for arm in ARMS:
        np.savez(folder/(arm+'.npz'), **logs[arm])
        torch.save(eb.fork.model_state(*nets[arm]), folder/(arm+'.pt'))
    te.save_json(folder, info)


def run(tree, fixed, out):
    te.configure()
    hashes = json.loads((out/'data.json').read_text())['hashes']
    with np.load(out/'data.npz') as f:
        train, test = f['train'], f['test']
    assert train.shape == (4096, 129) and test.shape == (2560, 129)
    for key, a in [('train', train), ('test', test)]:
        assert te.digest(a.tobytes()) == hashes[key]
    dev = Path(__file__).resolve().parent
    local = {Path(m.__file__).resolve() for m in list(sys.modules.values())
             if getattr(m, '__file__', None) and Path(m.__file__).resolve().parent == dev}
    info = dict(gpu=torch.cuda.get_device_name(), seed=eb.SEED, torch=str(torch.__version__),
                cuda=torch.version.cuda, data=hashes,
                revision=subprocess.check_output(['git','rev-parse','HEAD'], cwd=dev, text=True).strip(),
                code={p.name:te.digest(p.read_bytes()) for p in sorted(local)})
    print(info['gpu'], info['torch'], info['revision'])
    test = torch.tensor(test, device='cuda', dtype=torch.long)
    for order in ('SG', 'GS'):
        fit(out, tree, fixed, order, train, test, info)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
