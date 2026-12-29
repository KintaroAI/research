"""F173. Match actual time per seed on the F166 device, with fresh optimizers."""
import gc
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

import channel_stories as original
import check_channel_stories as audit
from check_channel_budget import prior_results
from crossed_graph import Step, digest, flat, write
from normalized_cost import check_reset, counters, device, signature

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00161-channel-clock.json'
WIDTH, CAP, TOL = 2048, 100000, .001
ARMS = ('Cycle', 'Butterfly')
SEEDS = (1461, 1462)
JOBS = [(a, s) for s in SEEDS for a in (ARMS if s == 1461 else ARMS[::-1])]
B = 4
GPU = 'NVIDIA GeForce RTX 4090'
read = original.read


def draws(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randperm(3200000, generator=g)[:CAP*B].view(CAP, B)


def next_step(k, seconds, budget):
    if k == 0:
        return 500
    assert 0 < seconds < budget and k < CAP
    regular = 1000 if k == 500 else (k//2000+1)*2000
    # Taper the last few blocks to avoid spending a whole evaluation interval extra.
    return min(regular, k+max(1, int(.9*(budget-seconds)*k/seconds)))


def rates(k, stop, seconds, budget):
    """Predict elapsed fraction from the last synchronization. Never consult loss."""
    def rate(n):
        fraction = min(1., n*seconds/k/budget) if k else 0.
        if fraction <= .7:
            return .0003*min(n/1000, 1.)
        return .00003+.000135*(1.+math.cos(math.pi*(fraction-.7)/.3))
    return torch.tensor([rate(n) for n in range(k+1, stop+1)], dtype=torch.float32)


def clock_check():
    gaps = []
    for ms in (9.55, 15.53):
        budget = 743.
        k = 0
        elapsed = 0.
        chunks = []
        while elapsed < budget and k < CAP:
            end = next_step(k, elapsed, budget)
            chunks.append(rates(k, end, elapsed, budget))
            elapsed += (end-k)*ms/1000
            k = end
        schedule = torch.cat(chunks)
        assert torch.equal(schedule[:14000], original.rates()[:14000])
        assert torch.all(schedule[1000:] <= schedule[999:-1])
        assert abs(schedule[-1].item()-.00003) < 1e-9
        assert 0 <= elapsed-budget <= ms/1000+1e-9
        gaps.append(abs(elapsed/budget-1))
    return gaps


def identity(cache, prior, base):
    """Bind the historical control to its full F166 audit, including archived weights."""
    spec = read(SPEC)
    assert spec['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    info, ident = audit.identity(base, cache, prior)
    verified = read(base/'verified.json')
    assert all(verified[k] == v for k, v in ident.items())
    result = prior_results(base, WIDTH, ident, info)
    assert result == verified['widths'][str(WIDTH)] and result['complete'] and result['dense_ok']
    assert result['device']['name'] == GPU
    ids, budgets, starts = {}, {}, {}
    for s in SEEDS:
        seed = str(s)
        idx = draws(s)
        assert idx.unique().numel() == CAP*B and signature(idx[:20000]) == info['draws'][seed]
        ids[seed] = signature(idx)
        dense = result['fits']['Dense-'+seed]
        assert dense['report']['bpb'] < 1.5 and dense['step'] == 20000
        budgets[seed] = dense['seconds']
        for arm in ARMS:
            key = arm+'-'+seed
            starts[key] = result['fits'][key]['initial']
    assert 2*sum(budgets.values())*(1+TOL) < 55*60
    return dict(driver=digest(Path(__file__)), spec_sha256=digest(SPEC), source=ident,
                f166=digest(base/'verified.json'), reader=info['source'],
                audit=digest(HERE/'check_channel_budget.py'), draws=ids, starts=starts,
                bigram=info['bigram'], device=result['device'], budgets=budgets,
                torch=torch.__version__)


def observations(info, cache, base):
    stream = info['stream']
    assert stream == read(base/'setup.json')['stream']
    corpus = stream['corpus']
    errors = stream['shift']+stream['overlaps']+corpus['overlaps']+corpus['shift_errors']
    assert info['bigram'] == corpus['bigram']
    assert info['batch'] == signature(original.data(cache, 'train')[draws(SEEDS[0])[:8]])
    pilot = original.rates()[:8].clone()
    pilot[3] = 0
    rows = info['rows']
    assert [r['arm'] for r in rows] == list(ARMS) and len({r['embed'] for r in rows}) == 1
    for r in rows:
        assert r['width'] == WIDTH and r['initial'] == info['starts'][r['arm']+'-1461']
        assert all(math.isfinite(r[k]) for k in ('link', 'before', 'after'))
        assert r['steps'][0]['first_batch'] and r['steps'][0]['first_rate']
        assert not any(v['first_batch'] or v['first_rate'] for v in r['steps'][1:])
    suffix = [s for r in rows for s in r['suffix']]
    assert info['clock'] == clock_check()
    def obs(metric, group, value, count):
        return dict(metric=metric, group=group, value=value, count=count)
    return [
        obs('errors', 'stream', errors, 3200000),
        obs('link', 'first to last', min(r['link'] for r in rows), len(rows)),
        obs('errors', 'known scores', info['errors'], B*512),
        obs('improvement', 'same batch', min(r['before']-r['after'] for r in rows), len(rows)),
        obs('suffix', 'prefix', max(suffix), len(suffix)),
        obs('parity', 'eight updates', int(all(original.cost.parity_ok(r, pilot) for r in rows)), len(rows)),
        obs('relative', 'clock', max(info['clock']), len(info['clock']))]


def admitted(info, cache, prior, base):
    assert all(info[k] == v for k, v in identity(cache, prior, base).items())
    assert info['observations'] == observations(info, cache, base)
    spec = read(SPEC)
    for obs, rule in zip(info['observations'], spec['input']+spec['control']+spec['measurement'], strict=True):
        assert all(obs[k] == rule[k] for k in ('metric', 'group'))
        assert obs['count'] >= rule['min_count']
        v, limit = obs['value'], rule['limit']
        assert {'==': v == limit, '<=': v <= limit, '>': v > limit}[rule['op']], obs


def setup(out, cache, prior, base):
    out.mkdir(parents=True, exist_ok=True)
    assert not (out/'setup.json').exists()
    info = identity(cache, prior, base)
    assert device(GPU) == info['device']
    stream = original.stream_check(cache)
    xs = original.data(cache, 'train')[draws(SEEDS[0])[:8]].cuda()
    info.update(batch=signature(xs), stream=stream, clock=clock_check(),
                errors=original.score_errors(xs[0]), rows=[])
    for arm in ARMS:
        r = original.qualify(arm, WIDTH, xs, original.rates().cuda())
        info['rows'].append(r)
        print(arm, r['before'], '->', r['after'])
        gc.collect()
    info['observations'] = observations(info, cache, base)
    write(out/'setup.json', info)
    print(info['observations'])
    admitted(info, cache, prior, base)


def status(history, budget, bigram):
    latest = history[-1]
    result = original.stop(history, bigram)
    if result in ('bigram', 'regression'):
        return result
    if latest['seconds'] >= budget:
        return 'complete' if latest['seconds'] <= budget*(1+TOL) else 'unmatched'
    return 'unmatched' if latest['step'] >= CAP else 'running'


def fit(out, arm, seed, ids, batches, valid, report, info):
    label = f'{arm}-{seed}'
    path = out/(label+'.json')
    assert not path.exists() and not (out/(label+'.pt')).exists()
    budget = info['budgets'][str(seed)]
    model = original.model_for(arm, WIDTH, seed)
    step = Step(model, batches[0])
    check_reset(step)
    assert signature(flat(model)) == info['starts'][label]
    meter = torch.empty((CAP, 2), device='cuda')
    schedule = torch.empty(CAP)
    stats = dict(arm=arm, width=WIDTH, seed=seed, setup=digest(out/'setup.json'),
                 initial=info['starts'][label], parameters=sum(p.numel() for p in model.parameters()),
                 device=info['device'], draws=info['draws'][str(seed)], budget=budget,
                 history=[], blocks=[], status='running', step=0, report=None)
    sec, k = 0., 0
    while True:
        if k == 0 or k in (500, 1000) or k % 2000 == 0 or sec >= budget:
            val = original.evaluate(model, valid)
            if not math.isfinite(val['bpb']):
                stats['status'] = 'nonfinite'
                break
            stats['history'].append(dict(step=k, seconds=sec, **val))
            stats['status'] = status(stats['history'], budget, info['bigram'])
            write(out/'progress.json', stats)
            print(label, k, 'sec', round(sec, 3), 'validation', round(val['bpb'], 5),
                  'error %', round(100*(1-val['accuracy']), 3), stats['status'])
            if stats['status'] != 'running':
                break
        end = next_step(k, sec, budget)
        schedule[k:end] = rates(k, end, sec, budget)
        lr = schedule[k:end].cuda()
        torch.cuda.synchronize()
        begin = time.perf_counter()
        for i in range(k, end):
            meter[i].copy_(step(batches[i], lr[i-k]))
        torch.cuda.synchronize()
        sec += time.perf_counter()-begin
        stats['blocks'].append(dict(step=end, seconds=sec))
        assert counters(step, end)
        assert torch.equal(step.batch, batches[end-1].long()) and torch.equal(step.lr, lr[-1])
        stats['step'] = end
        good = torch.isfinite(meter[k:end]).all().item()
        k = end
        if not good:
            stats['status'] = 'nonfinite'
            break
    if stats['status'] == 'complete':
        stats['report'] = original.evaluate(model, report, True)
        print(label, 'report', stats['report']['bpb'], stats['report']['accuracy'])
    checkpoint = out/(label+'.pt')
    torch.save({n: p.cpu() for n, p in model.state_dict().items()}, checkpoint)
    array = out/(label+'.npy')
    np.save(array, meter[:k].cpu().numpy(), allow_pickle=False)
    np.save(out/(label+'-rates.npy'), schedule[:k].numpy(), allow_pickle=False)
    stats.update(checkpoint=digest(checkpoint), meter=digest(array), rates=signature(schedule[:k]),
                 used_draws=signature(ids[:k]))
    write(path, stats)
    return stats


def run(out, cache, prior, base):
    info = read(out/'setup.json')
    admitted(info, cache, prior, base)
    assert device(GPU) == info['device']
    train = original.data(cache, 'train')
    valid = original.data(cache, 'validation', 256).cuda()
    report = original.data(cache, 'report', 2048).cuda()
    spent = 0.
    for arm, seed in JOBS:
        gc.collect()
        torch.cuda.empty_cache()
        ids = draws(seed)
        assert signature(ids) == info['draws'][str(seed)]
        assert spent + info['budgets'][str(seed)]*(1+TOL) < 55*60
        record = fit(out, arm, seed, ids, train[ids].cuda(), valid, report, info)
        spent += record['blocks'][-1]['seconds']
        if record['status'] != 'complete':
            raise RuntimeError('Fit stopped: inspect recorded failure before continuing')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('F173 requires Python assertions')
    {'setup': setup, 'run': run}[sys.argv[1]](*map(Path, sys.argv[2:]))
