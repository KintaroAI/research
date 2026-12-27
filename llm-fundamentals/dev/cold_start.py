"""F00055. Grow one branch from a random learner during its first pass."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
import torch

import long_absence as la
from long_absence import te, st, ex, ma, slow, rc

ROWS = la.EXTRA
RETURNS = 2*ex.ROWS
END = ROWS+RETURNS
POINTS = (512, 2048, ROWS)
WINDOW = 32


def training(seed):
    train, _, base = ma.text.corpora()
    fresh, held, metadata = ex.corpus()
    assert base == metadata['base']
    metadata['schedule'] = {}
    initial = {}
    for i, k in enumerate('SG'):
        starts = te.starts(len(train[k]), ROWS//te.BATCH, seed+i).flatten()
        assert torch.equal(starts.sort().values, torch.arange(0, len(train[k])-1, te.T))
        if seed == te.SEED:
            assert torch.equal(starts, la.novel_order(len(train[k]), 'GS' if k=='S' else 'SG'))
        metadata['schedule'][k] = te.digest(starts.numpy().tobytes())
        raw = torch.tensor(list(train[k]), device='cuda', dtype=torch.long)
        initial[k] = raw[starts.cuda()[:, None]+torch.arange(te.T+1, device='cuda')]
    return initial, *({k:torch.tensor(v, device='cuda', dtype=torch.long) for k,v in group.items()}
                      for group in (fresh, held)), metadata


def pattern(key):
    """Only the generator and diagnostic scorer know the original source."""
    cursor = {k:0 for k in key}
    for k in ex.visits(key):
        yield k, cursor[k]
        cursor[k] += 1
    assert cursor == {k:ex.ROWS for k in key}


def rate(opt, step):
    assert abs(opt.param_groups[0]['lr'] - .0001*min(1., step/64)) < 1e-12


def tick(live, opt, avg, row, t, alarm):
    _, values = rc.sv.update(live, opt, row, t)
    rate(opt, t)
    with torch.no_grad():
        torch._foreach_lerp_(list(avg.parameters()), list(live.parameters()), rc.RATE)
    alarm.observe(values[1])
    return values


def no_skill(t, probes, source):
    limit = {512:math.log2(27), 2048:4.5}.get(t, math.inf)
    return any(v['live']>limit for k,v in probes.items() if k.endswith('-'+source))


def detect(first):
    if not first:
        return dict(autonomous=False, reason='missed', delay=0)
    lag = first['step'] - ROWS
    if lag <= 0:
        return dict(autonomous=False, reason='premature', delay=0)
    assert lag <= WINDOW
    return dict(autonomous=True, reason='detected', delay=lag)


def recruit(a, key, seed, initial, tests):
    old, new = key
    net = te.Model(200, 0, seed).cuda()
    opt = slow.slow_optimizer(net)
    avg = deepcopy(net).requires_grad_(False)
    alarm, values, probes = ma.Alarm(), [], {}
    start = te.model_hash(net)
    for i,row in enumerate(initial[old],1):
        values.append(tick(net, opt, avg, row[None], i, alarm))
        if i in POINTS:
            probes[str(i)] = rc.read_live(net, tests)
            print(key, 'first', i, alarm.first, probes[str(i)], flush=True)
            if no_skill(i, probes[str(i)], old):
                break
    finished = i==ROWS
    base = rc.snapshot(net, opt, avg, i)
    if finished:
        for j in range(1, WINDOW+1):
            if alarm.first:
                break
            values.append(tick(net, opt, avg, initial[new][j-1:j], i+j, alarm))
    first = rc.check_alarm(values, alarm.first)
    detection = detect(first) if finished else dict(autonomous=False, reason='stopped', delay=0)
    lag = detection['delay']
    state = rc.snapshot(net, opt, avg, i+lag) if lag else base
    log = np.asarray(values)
    assert log.shape == (len(values), 2) and np.isfinite(log).all()
    slow.write_check(a.out, key+'-fork', state, dict(signals=log), a.action=='verify')
    info = dict(**detection, alarm=first, start=start, probes=probes, end=i,
                observed=len(values), parameters=sum(p.numel() for p in net.parameters()))
    print(key, 'split', detection, first, flush=True)
    return info, state, log[ROWS:ROWS+lag, 0]


def sequence(key, initial, fresh):
    yield from initial[key[1]]
    for k,j in pattern(key):
        yield fresh[k][j]


def costs(measures):
    return max(*measures['damage'].values(), *measures['novel_cost'].values())


def decision(info, arms):
    if len(arms)<2 or any(v['end']!=END for v in arms.values()):
        return dict(passed=False, stopped=True)
    ref, target = arms['fixed'], arms['winner']
    gap = ref['returns']['live'] - target['returns']['routed']
    pair = ref['returns']['routed'] - target['returns']['routed']
    tests = target['tests']
    worst = max(costs(tests[str(j)]) for j in (ROWS, END))
    learned = min(tests[str(ROWS)]['acquisition'].values())
    passed = worst<=.03 and learned>=.10 and gap>=.03
    return dict(passed=info['autonomous'] and passed, stopped=False, qualified=passed,
                worst_cost=worst, least_gain=learned, single_gain=gap, paired_gain=pair,
                paired_margin=pair>=.03)


def summarize(log, key, lag):
    n = len(log['choice'])
    def part(left, right):
        sub = slice(left-lag, right-lag)
        use = log['choice'][sub]
        assert len(use) == right-left
        return dict(length=len(use), saved_updates=int(use.sum()), best_saved=int(log['best'][sub].sum()),
                    changes=int(np.count_nonzero(np.diff(use))),
                    **{k:float(log[k][sub].mean()) for k in ('routed','live','saved')})
    result = dict(second=part(lag, min(n+lag, ROWS)))
    if n+lag == END:
        result['returns'] = part(ROWS, END)
        result['visits'] = [part(t,t+64) for t in range(ROWS, END, 64)]
        result['scores'] = st.summarize({k:v[ROWS-lag:] for k,v in log.items() if k!='total'},
                                        key, ex.visits(key))
        assert result['scores']['total']==result['returns']['routed']
    return result


def compete(a, key, mode, state, prior, initial, fresh, tests, before, fixed):
    nets, opts, steps = rc.restore(state)
    lag = len(prior)
    assert steps==[ROWS+lag,0]
    probes, stats, weights, counts = {}, {}, {}, {}
    traces, selected = [], []
    for i,row in enumerate(sequence(key,initial,fresh), 1):
        if i <= lag:
            continue
        raw, which = st.fit(nets, opts, steps, row[None], rc.allocation(mode))
        rate(opts[which], steps[which])
        traces.append(raw)
        selected.append(which)
        if i in (*POINTS, END):
            tag = str(i)
            test = st.readout(nets, tests)
            probes[tag] = test
            counts[tag] = list(steps)
            weights[tag] = [te.model_hash(net) for net in nets]
            ref = fixed['probes'][tag] if fixed else test
            stats[tag] = la.costs(test, before, before, ref, key)
            print(key, mode, i, steps, stats[tag], flush=True)
            if mode=='winner' and i<ROWS and costs(stats[tag])>.15:
                break
    log = st.make_trace(torch.stack(traces), selected)
    log['total'] = np.r_[prior,log['routed']]
    assert len(log['total'])==i and sum(steps)==ROWS+i
    assert all(np.isfinite(v).all() for v in log.values())
    np.testing.assert_array_equal(log['choice'], log['best'] if mode=='winner' else np.zeros_like(log['choice']))
    for opt,n in zip(opts,steps):
        assert all(int(s['step'])==n for s in opt.state.values())
    if mode=='fixed':
        assert len({v[1] for v in weights.values()})==1 and steps[1]==0
    pair = [dict(model=m.state_dict(), opt=o.state_dict(), step=n) for m,o,n in zip(nets,opts,steps)]
    slow.write_check(a.out, key+'-'+mode, pair, log, a.action=='verify')
    return dict(end=i, probes=probes, tests=stats, hashes=weights, steps=counts,
                **summarize(log,key,lag)), log


def experiment(a, seed=te.SEED):
    te.configure()
    initial, fresh, tests, meta = training(seed)
    if a.action=='run':
        if a.out.exists() and any(a.out.iterdir()):
            raise FileExistsError('Choose an empty folder')
        a.out.mkdir(parents=True, exist_ok=True)
    report = dict(arms={}, decisions={}, starts={}, data=meta, seed=seed, torch=str(torch.__version__),
                  script=te.digest(Path(__file__).read_bytes()), device=torch.cuda.get_device_name())
    for key in ('SG','GS'):
        info, state, prior = recruit(a, key, seed, initial, tests)
        report['starts'][key] = info
        arms, logs = {}, {}
        if info['end']==ROWS:
            before = info['probes'][str(ROWS)]
            for mode in ('fixed','winner'):
                arms[mode],logs[mode] = compete(a, key, mode, state, prior, initial, fresh, tests,
                                                before, arms.get('fixed'))
            for col in ('routed','live','saved'):
                assert logs['fixed'][col][0]==logs['winner'][col][0]
        report['arms'][key] = arms
        report['decisions'][key] = decision(info,arms)
        print(key,report['decisions'][key],flush=True)
    assert len({v['start'] for v in report['starts'].values()})==1
    report['passed'] = all(v['passed'] for v in report['decisions'].values())
    if a.action=='run':
        te.save_json(a.out, report)
    else:
        assert json.loads((a.out/'summary.json').read_text())==report


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    if args.action=='page':
        from cold_page import render
        render(args.out)
    else:
        experiment(args)
