"""F102. Distill parent choices into letter-transition scores and open both branches on close calls."""
from pathlib import Path
import json
import sys
import time

import numpy as np
import torch

import frozen_tree as ft
from frozen_tree import te

MANIFEST = '09e16c37ab83fa3f1db6bc38dd488aaf74ce250c53e1187dfed1a3c5e68c5aee'
P = 32
FIT = 3072
BATCH = 256
ALPHABET = b' abcdefghijklmnopqrstuvwxyz'
IDS = np.full(256, -1, np.int64)
IDS[list(ALPHABET)] = np.arange(27)


def archive(source, order):
    manifest = (source/'SHA256SUMS').read_bytes()
    assert te.digest(manifest) == MANIFEST
    records = {key: sha for sha, key in (line.split() for line in manifest.decode().splitlines())}
    for key in ['data.npz', order+'/frozen.npz', order+'/tree.pt', order+'/flat.pt']:
        assert te.digest((source/key).read_bytes()) == records['./'+key]


def counts(x, y, z):
    return np.bincount((x*729+y*27+z).ravel(), minlength=27**3).reshape(27,27,27)


def fit_table(prefix, choices):
    """Only the first 33 input bytes and the recorded parent decisions are available."""
    assert prefix.shape == (len(choices), P+1)
    bcost, tcost = [], []
    for j in (0, 1):
        rows = IDS[prefix[choices == j]]
        assert len(rows) and rows.min() >= 0
        bi = np.bincount((rows[:,:-1]*27+rows[:,1:]).ravel(), minlength=729).reshape(27,27) + .5
        bi /= bi.sum(-1, keepdims=True)
        tri = counts(rows[:,:-2], rows[:,1:-1], rows[:,2:]) + 8*bi[None]
        tri /= tri.sum(-1, keepdims=True)
        bcost.append(-np.log2(bi))
        tcost.append(-np.log2(tri))
    return np.stack(bcost, -1), np.stack(tcost, -1)


def table_cost(table, prefix):
    assert prefix.shape[1] == P+1
    bi, tri = table
    ids = IDS[prefix]
    assert ids.min() >= 0
    loss = bi[ids[:,0],ids[:,1]] + tri[ids[:,:-2],ids[:,1:-1],ids[:,2:]].sum(1)
    return loss / P


def gap(cost):
    return np.abs(cost[:,0] - cost[:,1])


def cutoff(cost):
    return np.quantile(gap(cost), [.25,.5], method='linear')


def calibrate(source, order):
    with np.load(source/'data.npz') as a, np.load(source/order/'frozen.npz') as b:
        prefixes = a['train'][:,:P+1]
        past = b['train'][:,:P].mean(1, dtype=np.float64) / np.log(2)
        choices = b['choice']
        np.testing.assert_array_equal(past.argmin(1), choices)
    table = fit_table(prefixes[:FIT], choices[:FIT])
    calibration = table_cost(table, prefixes[FIT:])
    return table, np.stack([cutoff(calibration), cutoff(past[FIT:])])


def allowed(cost, limit):
    pair = cost.argmin(1)
    expand = gap(cost) <= limit
    return (pair[:,None] == np.arange(4)//2) | expand[:,None]


def restore(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    models = []
    for entry in state:
        net = te.Model(200, 0, 2701)
        net.load_state_dict(entry['model'])
        models.append(net.eval().requires_grad_(False).cuda())
    return models


def hash_models(nets):
    return [te.model_hash(net) for net in nets]


def predict(net, rows):
    logits, _ = net(rows[:,:-1])
    return te.losses(logits, rows[:,1:]).reshape(len(rows), -1)


def dispatch(nets, rows, eligible):
    """No model sees a row unless requested. Retrieve just the losses needed for this stage."""
    out = torch.full((len(rows),len(nets)), float('inf'), dtype=torch.double, device=rows.device)
    for j, net in enumerate(nets):
        selected = np.flatnonzero(eligible[:,j])
        if not len(selected):
            continue
        index = torch.from_numpy(selected).to(rows.device)
        for ids in index.split(BATCH):
            out[ids,j] = predict(net, rows.index_select(0,ids)).double().mean(1)
    return out.cpu().numpy()


def deploy(nets, rows, prefix, table, limit):
    if limit is None:
        mask = np.ones((len(prefix),4), bool)
    else:
        mask = allowed(table_cost(table, prefix), limit)
    scores = dispatch(nets, rows[:,:P+1], mask)
    choice = scores.argmin(1)
    # A second call scores just one winner, rebuilding its prefix without a KV cache.
    winner = np.arange(4) == choice[:,None]
    cost = dispatch(nets, rows, winner).min(1)
    suffix = (128*cost - P*scores.min(1))/(128-P)/np.log(2)
    return choice, suffix, int(mask.sum())


def benchmark(nets, rows, prefix, table, limits):
    """Rotate timing order. Include selection, grouping and the full winner pass."""
    names = ['cheap25','cheap50','free']
    timings = {name: [] for name in names}
    expected = {}
    for i in range(10):
        for j in np.roll(np.arange(3), i):
            key = names[j]
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = deploy(nets, rows, prefix, table, [*limits, None][j])
            torch.cuda.synchronize()
            elapsed = 1000*(time.perf_counter() - start)
            if i == 0:
                expected[key] = result
            else:
                for a,b in zip(expected[key], result):
                    np.testing.assert_array_equal(a, b)
                timings[key].append(elapsed)
    return expected, timings


@torch.inference_mode()
def run(base, source, out, order):
    assert order in ('SG', 'GS')
    if (out/f'{order}.npz').exists():
        raise FileExistsError('Use a new directory')
    te.configure()
    archive(source, order)
    table, limits = calibrate(source, order)
    with np.load(out/'data.npz') as log:
        samples = log['test']
    digest = te.digest(samples.tobytes())
    assert digest == json.loads((out/'data.json').read_text())['hash']
    print(order, 'thresholds', limits.tolist(), flush=True)
    nets = {arm:restore(source/order/(arm+'.pt')) for arm in ('tree','flat')}
    nets['frozen'] = ft.eb.returns.restore(ft.original(base, order), ft.eb.SEED)[0]
    for net in nets['frozen']:
        net.eval().requires_grad_(False)
    initial = {name:hash_models(group) for name,group in nets.items()}
    rows = torch.tensor(samples, device='cuda', dtype=torch.long)
    prefix = samples[:,:P+1]
    # Run the conditional system before collecting extra per-model audit forecasts.
    actual, times = benchmark(nets['tree'], rows, prefix, table, limits[0])
    raw = {k:ft.inspect(models, rows) for k,models in nets.items()}
    assert initial == {name:hash_models(group) for name,group in nets.items()}
    cheap = table_cost(table, prefix)
    choices = []
    for i,(method,(selected, observed, candidates)) in enumerate(actual.items()):
        mask = allowed(cheap, limits[0,i]) if i < 2 else np.ones((len(rows),4),bool)
        assert candidates == int(mask.sum())
        scores = raw['tree'][:,:P].sum(1,dtype=np.float64)
        expected = np.where(mask, scores, np.inf).argmin(1)
        np.testing.assert_array_equal(selected, expected)
        costs = raw['tree'][np.arange(len(rows)),P:,expected].mean(1,dtype=np.float64)/np.log(2)
        delta = np.max(np.abs(observed-costs))
        print(order, method, 'candidates', candidates, 'ms', np.median(times[method]),
              'max suffix difference', delta, flush=True)
        assert delta < .00005
        choices.append(selected)
    np.savez(out/f'{order}.npz', **raw, table=cheap, cutoffs=limits, routes=np.stack(choices),
             bi=table[0], tri=table[1],
             deployed=np.stack([item[1] for item in actual.values()]))
    report = dict(inputs=digest, order=order, weights=initial, gpu=torch.cuda.get_device_name(),
                  code={p.name:te.digest(p.read_bytes()) for p in
                        (Path(__file__), Path(ft.__file__), Path(te.__file__))},
                  table_bytes=sum(a.nbytes for a in table), torch=str(torch.__version__),
                  timing_ms=times, batch=BATCH)
    (out/f'{order}.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:4]), sys.argv[4])
