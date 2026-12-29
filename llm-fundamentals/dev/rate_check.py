"""F148: cross graph replay with peak learning rate on the F146 Dense prefix."""
import gc
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

from crossed import HEAD, sinusoid
from crossed_graph import Step, digest, flat, write
from story_corpus import fingerprint
import story_depth as f146

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent / 'tasks/00136-rate-check.json'
B, T, N, SEED = 8, 2048, 20_000, 1461
VALIDATE = (0, 500, 1200, 3000, 6000, 7700, 10000, 12000, 15400, N)
ARMS = ('graph-high', 'eager-high', 'eager-low', 'graph-low')
PEAK = {'high': .0015, 'low': .0003}

# F146 setup, before the first Dense fit. The source hash covers all four modules.
MANIFEST = '17154126598ca972665402d027a2a30a3ea6745b2d669b2b60da754a98ac1155'
INITIAL = 'a86cb28b6897b66b4ee925012439e507784ecfc5c2d32db2a92a1a9470377402'
ORDER = '6a8ec283abe20bf2385d26eb7f8736ad95237649220ed46d41b04b0d11afa108'
SOURCES = '872a9b447cc8c8b446bb4b7c7df0169db3639e19b658bb2c799c5cb93debb754'


def schedule(rate):
    s = torch.arange(1, N+1, dtype=torch.float64)
    return (PEAK[rate] * (s/1000).clamp(max=1)).float()


def identity(cache):
    assert (f146.B, f146.T, f146.STEPS) == (B, T, 100_000)
    assert digest(cache/'manifest.json') == MANIFEST
    manifest = json.loads((cache/'manifest.json').read_text())
    for split, total in [('train', 800000), ('validation', 256), ('report', 4096)]:
        raw = np.memmap(cache/f'{split}.bin', dtype='u1', mode='r')
        assert len(raw) == total*T+1 and fingerprint(raw) == manifest[split]['sha']
    sources = f146.sources()
    assert fingerprint(json.dumps(sources, sort_keys=True).encode()) == SOURCES
    sources['rate_check'] = digest(Path(__file__))
    device = torch.cuda.get_device_name()
    assert torch.cuda.device_count() == 1 and 'RTX 3090' in device
    return dict(source=sources, spec_sha256=digest(SPEC), cache=manifest, gpu=device,
                torch=str(torch.__version__), initial=INITIAL, draws=ORDER)


def prefix():
    idx, signature = f146.draws(SEED)
    assert idx.shape == (100000, B) and signature == ORDER
    assert torch.equal(schedule('high').cuda(), f146.rates()[:N])
    return idx[:N]


def shift_errors(raw, data, ids):
    """Compare both halves of the GPU view with separately shifted raw rows."""
    inputs, targets = raw[:-1].reshape(-1, T), raw[1:].reshape(-1, T)
    errors = 0
    for chunk in ids.flatten().split(2048):
        gpu_rows = data[chunk].cpu().numpy()
        indices = chunk.cpu().numpy()
        errors += np.count_nonzero(gpu_rows[:, :-1] != inputs[indices])
        errors += np.count_nonzero(gpu_rows[:, 1:] != targets[indices])
    return int(errors)


def initialize(first, graph):
    model = f146.reader('Dense', SEED)
    step = Step(model, first, graph)
    assert fingerprint(flat(model).cpu().numpy()) == INITIAL
    if graph:
        assert len(step.opt.state) == len(list(model.parameters()))
        assert not torch.stack([buf.any() for s in step.opt.state.values() for buf in s.values()]).any()
    else:
        assert not step.opt.state
    return step


def check_step(step, batch, rate, n):
    counters = torch.stack([step.opt.state[p]['step'] for p in step.model.parameters()])
    return int(not (torch.equal(batch.long(), step.batch) and torch.equal(rate, step.lr)
                    and torch.all(counters == n)))


def compare(train, idx, rate):
    first = train[idx[0]]
    rates = schedule(rate).cuda()
    steps = [initialize(first, graph) for graph in (True, False)]
    start = flat(steps[0].model)
    values = []
    stale = errors = 0
    for i in range(8):
        x = train[idx[i]]
        values.append(torch.stack([step(x, rates[i]).clone() for step in steps]))
        errors += sum(check_step(step, x, rates[i], i+1) for step in steps)
        stale += int(not torch.equal(x, first) and not torch.equal(rates[i], rates[0]))
    values = torch.stack(values)
    assert torch.isfinite(values).all()
    captured, eager = (flat(step.model) for step in steps)
    displacement = float((eager-start).norm())
    assert displacement > 0 and (captured-start).norm() > 0
    return dict(values=values.tolist(), errors=errors, detected=stale, shift=displacement,
                loss=float((values[:, 0, 0]-values[:, 1, 0]).abs().max()),
                relative=float((captured-eager).norm())/displacement)


def pilot(out, train, idx, valid):
    step = initialize(train[idx[0]], True)
    rates = schedule('low').cuda()
    trace = torch.empty(3000, 2, device='cuda')
    errors = 0
    for i in range(3000):
        x = train[idx[i]]
        trace[i].copy_(step(x, rates[i]))
        if i+1 in (999, 1000, 1001):
            errors += check_step(step, x, rates[i], i+1)
    assert torch.isfinite(trace).all()
    score = f146.evaluate(step.model, valid)
    f146.store(step.model.state_dict(), out/'pilot.pt')
    return dict(errors=errors, valid=score, sha=digest(out/'pilot.pt'),
                trace=trace.view(30, 100, 2).mean(1).tolist())


def setup(out, cache):
    out.mkdir(exist_ok=True, parents=True)
    assert not any(out.iterdir()), 'Choose a fresh output directory.'
    evidence = identity(cache)
    obs = []
    def add(metric, group, value, count):
        obs.append(dict(metric=metric, group=group, value=value, count=count))
        print(obs[-1])

    train, valid = (f146.rows(cache, k) for k in ('train', 'validation'))
    idx = prefix()
    for name, subset, ids in [('train', train, idx), ('validation', valid, torch.arange(256, device='cuda'))]:
        raw = np.memmap(cache/f'{name}.bin', dtype='u1', mode='r')
        errors = shift_errors(raw, subset, ids)
        add('shift errors', 'train prefix' if name == 'train' else name, errors, ids.numel()*T)
    add('repeat rows', 'train prefix', idx.numel()-idx.unique().numel(), idx.numel())
    yes, no, error = f146.check_scorer(valid)
    size = T*len(valid)
    add('accuracy', 'oracle', yes/size, size)
    add('accuracy', 'rotated', no/size, size)
    add('uniform error', 'validation', error, size)
    suffix = f146.prefix_test(f146.reader('Dense', SEED), train[idx[0]][:, :-1].long())
    add('suffix effect', 'train', max(suffix), len(suffix))
    pairs = {}
    for rate in PEAK:
        row = pairs[rate] = compare(train, idx, rate)
        add('buffer or step errors', rate, row['errors'], 16)
        add('stale detection', rate, row['detected']/7, 7)
        add('loss difference', rate, row['loss'], 8)
        add('relative displacement error', rate, row['relative'], 1)
        gc.collect()
    trial = pilot(out, train, idx, valid)
    add('bits per byte', 'graph low 3000', trial['valid']['bpb'], size)
    add('buffer or step errors', 'graph low pilot', trial['errors'], 3)
    write(out/'setup.json', dict(**evidence, observations=obs, pairs=pairs,
                                 pilot=trial, suffix=suffix))


@torch.no_grad()
def weights(model):
    # Dense projection order is [input, head, Q/K/V, dimension].
    w = torch.stack([layer.qkv.weight for layer in model.layers])
    return w.view(len(model.layers), -1, 3, HEAD).square().mean((1, 3)).sqrt()


@torch.no_grad()
def projected(model, x):
    layer = model.layers[0]
    with torch.autocast('cuda', dtype=torch.bfloat16):
        h = model.embed(x) + sinusoid(model.width, x.device)[:T]
        z = layer.qkv(layer.norm1(h))
    return z.float().reshape(-1, 3, HEAD).square().mean((0, 2)).sqrt()


def checkpoint(out, name, n, model, valid):
    score = f146.evaluate(model, valid)
    activation = projected(model, valid[:B, :-1].long()).tolist()
    if not all(map(math.isfinite, [*score.values(), *activation])):
        raise FloatingPointError('nonfinite validation or projection')
    path = out/f'{name}-{n}.pt'
    f146.store(model.state_dict(), path)
    row = dict(step=n, **score, first_rms=activation, sha=digest(path))
    print(name, n, 'validation', round(score['bpb'], 6), 'QKV RMS', activation)
    return row


def restore(step, path, signature, name):
    saved = torch.load(path, weights_only=True, map_location='cpu')
    info = saved['info']
    assert info['setup'] == signature and info['name'] == name
    step.model.load_state_dict(saved['model'])
    for p, state in zip(step.model.parameters(), saved['optimizer'], strict=True):
        for k, value in state.items():
            if step.graph is None:
                step.opt.state[p][k] = value.cuda()
            else:
                step.opt.state[p][k].copy_(value)
        assert int(step.opt.state[p]['step']) == len(info['trace'])
    return info


def fit(out, name, train, valid, report, idx, signature):
    final = out/f'{name}.json'
    resume = out/f'{name}-resume.pt'
    if final.exists():
        assert json.loads(final.read_text())['setup'] == signature
        print(name, 'already finished')
        return
    mode, rate = name.split('-')
    lr = schedule(rate).cuda()
    step = initialize(train[idx[0]], mode == 'graph')
    model = step.model
    info = dict(name=name, setup=signature, seed=SEED, draws=ORDER, initial=INITIAL,
                lr_sha=fingerprint(lr.cpu().numpy()), validation=[], trace=[], weight_rms=[])
    if resume.exists():
        info = restore(step, resume, signature, name)
    else:
        info['validation'].append(checkpoint(out, name, 0, model, valid))
        info['weight_rms'].append(weights(model).tolist())

    meter = torch.empty(100, 2, device='cuda')
    for base in range(len(info['trace']), N, 100):
        for j in range(100):
            i = base+j
            meter[j].copy_(step(train[idx[i]], lr[i]))
        n = base+100
        rms = weights(model)
        if not (torch.isfinite(meter).all() and torch.isfinite(rms).all()):
            info['stop'] = dict(step=n, reason='nonfinite update in last 100')
            f146.store(dict(meter=meter.cpu(), rms=rms.cpu()), out/f'{name}-nonfinite.pt')
            break
        info['trace'].extend(meter.tolist())
        info['weight_rms'].append(rms.tolist())
        if n in VALIDATE:
            assert not check_step(step, train[idx[n-1]], lr[n-1], n)
            try:
                info['validation'].append(checkpoint(out, name, n, model, valid))
            except FloatingPointError as exc:
                info['stop'] = dict(step=n, reason=str(exc))
                break
        if n % 2000 == 0 and n < N:
            print(name, n, 'train nats and norm', meter.mean(0).tolist(), 'layer 1', rms[0].tolist())
            f146.store(dict(info=info, model=model.state_dict(),
                             optimizer=[step.opt.state[p] for p in model.parameters()]), resume)
    else:
        score = f146.evaluate(model, report)
        if all(map(math.isfinite, score.values())):
            info['report'] = score
        else:
            info['stop'] = dict(step=N, reason='nonfinite report')
    write(final, info)
    resume.unlink(missing_ok=True)
    print(name, info.get('report', info.get('stop')))


def train_all(out, cache):
    evidence = json.loads((out/'setup.json').read_text())
    for k, value in identity(cache).items():
        assert evidence[k] == value, k
    signature = digest(out/'setup.json')
    pilot_check = json.loads((out/'pilot-audit.json').read_text())
    assert pilot_check['setup'] == signature and pilot_check['passed']
    data = [f146.rows(cache, k) for k in ('train', 'validation', 'report')]
    idx = prefix()
    for name in ARMS:
        fit(out, name, *data, idx, signature)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == '__main__':
    {'setup': setup, 'train': train_all}[sys.argv[1]](*map(Path, sys.argv[2:]))
