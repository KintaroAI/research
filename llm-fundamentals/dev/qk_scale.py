"""F151 real-input preflight, matched short timings and 20k training."""
import gc
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from crossed_graph import Step, digest, flat, write
from qk_scale_model import NAMES, initial, configure, cpu_check, check_vectors
import rate_check as rates
import rate_check_verify as previous
import story_depth as f146
from story_corpus import fingerprint

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00139-qk-scale.json'
ARCHIVE = 'e3df9e92b728bf7df9021657d57a243fa8f6294d71ff20b471ccb1f691af12fa'
START = dict(Dense=rates.INITIAL, Cross='4cb037ca1f98258f9bd5fa60af73e477da19e044ae427c408ceb240c8bb766c6')


def identity(cache, base):
    assert digest(base/'verified.json') == ARCHIVE
    archived = json.loads((base/'verified.json').read_text())
    assert archived['setup'] == digest(base/'setup.json')
    history = json.loads((base/'setup.json').read_text())
    for field, value in rates.identity(cache).items():
        assert history[field] == value, field
    for key, value in archived['source'].items():
        assert digest(HERE/f'{key}.py') == value
    extra = {name: digest(HERE/(name+'.py')) for name in (
        'rate_check_verify', 'story_attention', 'qk_scale', 'qk_scale_model')}
    return dict(source=extra, spec_sha256=digest(SPEC), f148=ARCHIVE, gpu=history['gpu'],
                torch=history['torch'], initial=START, draws=rates.ORDER,
                lr_sha=fingerprint(rates.schedule('high').numpy()))


@torch.no_grad()
def recheck(base, cache):
    archived = json.loads((base/'verified.json').read_text())
    setup = json.loads((base/'setup.json').read_text())
    held = previous.data(cache, setup)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        result = previous.audit_one(base, 'graph-high', held, setup, archived['setup'])
    assert result == archived['fits']['graph-high']
    return result


def build(name, example, graph=True):
    model = configure(initial(name), name).cuda()
    step = Step(model, example, graph)
    assert fingerprint(flat(model).cpu().numpy()) == START[model.arm]
    if graph:
        assert len(step.opt.state) == len(list(model.parameters()))
        assert not torch.stack([v.any() for s in step.opt.state.values() for v in s.values()]).any()
    return step


def graph_check(name, train, idx, lr):
    first = train[idx[0]]
    graph, eager = build(name, first), build(name, first, False)
    future = f146.prefix_test(graph.model, first[:, :-1].long())
    start = flat(graph.model)
    err, values = 0, []
    for i in range(8):
        x = train[idx[i]]
        values.append(torch.stack([graph(x, lr[i]).clone(), eager(x, lr[i]).clone()]))
        err += rates.check_step(graph, x, lr[i], i+1)
    actual, target = flat(graph.model), flat(eager.model)
    shift = float((target-start).norm())
    assert shift > 0 and (actual-start).norm() > 0 and torch.isfinite(torch.stack(values)).all()
    return dict(future=future, errors=err, values=torch.stack(values).tolist(),
                relative=float((actual-target).norm())/shift, shift=shift)


def setup(out, cache, base):
    out.mkdir(exist_ok=True, parents=True)
    assert not any(out.iterdir()), 'Use a fresh directory'
    evidence = identity(cache, base)
    obs = []
    def add(metric, group, value, count):
        obs.append(dict(metric=metric, group=group, value=value, count=count))
        print(obs[-1])

    dense = recheck(base, cache)
    add('collapse', 'F148 graph-high', dense['max_increase_after_milestone'], len(dense['validation']))
    train, valid = (f146.rows(cache, k) for k in ('train', 'validation'))
    idx = rates.prefix()
    lr = rates.schedule('high').cuda()
    assert idx.unique().numel() == idx.numel()
    for name, data, ids in [('train', train, idx), ('validation', valid, torch.arange(256, device='cuda'))]:
        raw = np.memmap(cache/f'{name}.bin', dtype='u1', mode='r')
        add('shift errors', 'train prefix' if name == 'train' else name,
            rates.shift_errors(raw, data, ids), ids.numel()*2048)
    yes, no, error = f146.check_scorer(valid)
    n = len(valid)*2048
    add('accuracy', 'oracle', yes/n, n)
    add('accuracy', 'rotated', no/n, n)
    add('uniform error', 'validation', error, n)
    checks = {}
    for name in NAMES:
        exact = cpu_check(name, valid[0].long().cpu())
        check = graph_check(name, train, idx, lr)
        checks[name] = dict(cpu=exact, graph=check)
        add('logit error', name, exact['logits'], 2048*256)
        add('relative gradient error', name, max(exact['grad']), len(exact['grad']))
        add('suffix effect', name, max(check['future']), len(check['future']))
        add('buffer or step errors', name, check['errors'], len(check['values']))
        add('relative displacement error', name, check['relative'], 1)
        if name.endswith('RMS'):
            records = check_vectors(name, train[idx[0]][:, :-1].long())
            checks[name]['vectors'] = records
            add('logit change', name, exact['changed'], 2048*256)
            add('amplified raw score', name, min(r['raw'] for r in records), len(records))
            add('QK difference', name, max(r['qk'] for r in records), len(records)*8*2048*4*2)
            add('V changes', name, sum(r['v'] for r in records), len(records)*8*2048*4)
            add('score bound', name, max(max(r['direct'], r['repaired']) for r in records), len(records))
        gc.collect()
    write(out/'setup.json', dict(**evidence, observations=obs, checks=checks, dense=dense))


def clock(name, train, idx, lr):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    step = build(name, train[idx[0]])
    meter = torch.empty(88, 2, device='cuda')
    for i in range(8):
        meter[i].copy_(step(train[idx[i]], lr[i]))
    ms = []
    for start in range(8, 88, 16):
        torch.cuda.synchronize()
        tick = time.perf_counter()
        for i in range(start, start+16):
            meter[i].copy_(step(train[idx[i]], lr[i]))
        torch.cuda.synchronize()
        ms.append(1000*(time.perf_counter()-tick)/16)
    assert torch.isfinite(meter).all() and not rates.check_step(step, train[idx[87]], lr[87], 88)
    return dict(name=name, ms=ms, MiB=torch.cuda.max_memory_allocated()/2**20)


def snapshot(out, name, n, model, valid):
    score = f146.evaluate(model, valid)
    if not all(map(math.isfinite, score.values())):
        raise FloatingPointError
    path = out/f'{name}-{n}.pt'
    f146.store(model.state_dict(), path)
    print(name, n, score)
    return dict(step=n, **score, sha=digest(path))


def fit(name, out, train, valid, report, idx, lr, signature):
    final = out/f'{name}.json'
    resume = out/f'{name}-resume.pt'
    if final.exists():
        assert json.loads(final.read_text())['setup'] == signature
        return
    step = build(name, train[idx[0]])
    model = step.model
    if resume.exists():
        record = rates.restore(step, resume, signature, name)
    else:
        record = dict(name=name, setup=signature, seed=1461, initial=START[model.arm],
                      params=sum(p.numel() for p in model.parameters()), draws=rates.ORDER,
                      lr_sha=fingerprint(lr.cpu().numpy()), trace=[], seconds=[],
                      validation=[snapshot(out, name, 0, model, valid)])
    meter = torch.empty(100, 2, device='cuda')
    for start in range(len(record['trace']), 20000, 100):
        torch.cuda.synchronize()
        tick = time.perf_counter()
        for i in range(start, start+100):
            meter[i-start].copy_(step(train[idx[i]], lr[i]))
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-tick
        n = start+100
        if not torch.isfinite(meter).all():
            record['stop'] = dict(step=n, reason='nonfinite training')
            f146.store(meter.cpu(), out/f'{name}-nonfinite.pt')
            break
        record['seconds'].append(elapsed)
        record['trace'].extend(meter.tolist())
        if n in rates.VALIDATE:
            assert not rates.check_step(step, train[idx[i]], lr[i], n)
            try:
                record['validation'].append(snapshot(out, name, n, model, valid))
            except FloatingPointError:
                record['stop'] = dict(step=n, reason='nonfinite validation')
                break
        if n % 2000 == 0:
            print(name, n, 'nats, norm', meter.mean(0).tolist(), 'seconds', round(sum(record['seconds']), 3))
            if n < 20000:
                f146.store(dict(info=record, model=model.state_dict(),
                                 optimizer=[step.opt.state[p] for p in model.parameters()]), resume)
    else:
        score = f146.evaluate(model, report)
        if all(map(math.isfinite, score.values())):
            record['report'] = score
        else:
            record['stop'] = dict(step=20000, reason='nonfinite report')
    write(final, record)
    print(name, 'final', record.get('report', record.get('stop')))
    resume.unlink(missing_ok=True)


def run(out, cache, base):
    evidence = json.loads((out/'setup.json').read_text())
    for k, v in identity(cache, base).items():
        assert evidence[k] == v, k
    sys.path.insert(0, str(HERE.parents[1]))
    from research_lab.campaign import preflight
    assert preflight({'id': 'qk-scale'}, SPEC, out/'setup.json')['passed']
    signature = digest(out/'setup.json')
    train, valid, report = (f146.rows(cache, k) for k in ('train', 'validation', 'report'))
    idx, lr = rates.prefix(), rates.schedule('high').cuda()
    timing = out/'timing.json'
    if not timing.exists():
        rng, rows = random.Random(151), []
        for r in range(3):
            jobs = list(NAMES)
            rng.shuffle(jobs)
            for name in jobs:
                row = dict(round=r, **clock(name, train, idx, lr))
                print(row)
                rows.append(row)
        write(timing, dict(setup=signature, rows=rows))
    else:
        assert json.loads(timing.read_text())['setup'] == signature
    for name in NAMES[1:]:
        gc.collect()
        torch.cuda.empty_cache()
        fit(name, out, train, valid, report, idx, lr, signature)


if __name__ == '__main__':
    {'setup': setup, 'run': run}[sys.argv[1]](*map(Path, sys.argv[2:]))
