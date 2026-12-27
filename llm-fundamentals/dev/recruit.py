"""F00045. Branch at the first surprise. Each row supplies 128 causal targets."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import numpy as np
import torch

import small_steps as ss
from small_steps import st, sv, slow, ex, te
from average_alarm import ma, RATE
from block_writing import resume

PREFIX, NOVEL, SPAN = 256, 512, 64
POINTS = (8, 128, NOVEL, *(NOVEL + i*SPAN for i in range(1, 9)))
ARMS = ('fixed', 'labeled', 'winner')


def stream(key):
    """Source letters select the input. Only the privileged diagnostic sees labels."""
    assert key in ('SG', 'GS')
    old, new = key
    sources = new*NOVEL + (old*SPAN + new*SPAN)*4
    cursor = {old: PREFIX, new: 0}
    for letter in sources:
        yield letter, cursor[letter]
        cursor[letter] += 1
    assert cursor == {old: 512, new: 768}


def read_live(net, tests):
    result = {}
    for name, rows in tests.items():
        raw = torch.cat([sv.predict(net, x) for x in rows.split(32)])
        cost = float(raw.double().mean()) / math.log(2)
        assert math.isfinite(cost)
        result[name] = dict(live=cost, routed=cost)
    return result


def tick(live, opt, shadow, row, step, alarm):
    raw, values = sv.update(live, opt, row, step)
    assert abs(opt.param_groups[0]['lr'] - .0001) < 1e-12
    with torch.no_grad():
        torch._foreach_lerp_(list(shadow.parameters()), list(live.parameters()), RATE)
    alarm.observe(values[1])
    return raw, values


def snapshot(live, opt, shadow, step):
    assert all(int(v['step']) == step for v in opt.state.values())
    return deepcopy(dict(live=live.state_dict(), opt=opt.state_dict(),
                         saved=shadow.state_dict(), step=step))


def restore(state):
    live = te.Model(200, 0).cuda()
    live.load_state_dict(state['live'])
    saved = te.Model(200, 0).cuda()
    saved.load_state_dict(state['saved'])
    opt = slow.slow_optimizer(live)
    opt.load_state_dict(deepcopy(state['opt']))
    return (live, saved), (opt, slow.slow_optimizer(saved)), [state['step'], 0]


def check_alarm(values, observed):
    """Independent vectorized recount of the first crossing (no snapshot rounding)."""
    x = np.asarray(values, dtype=np.float64)
    assert np.isfinite(x).all()
    windows = np.lib.stride_tricks.sliding_window_view(x[:, 1], 132)
    past = windows[:, :128]
    limit = past.mean(1) + np.maximum(.1, 3*past.std(1))
    crossed = np.flatnonzero(windows[:, -4:].mean(1) > limit)
    step = int(crossed[0])+132 if len(crossed) else None
    assert step == (observed['step'] if observed else None)
    return {k: v for k, v in observed.items() if k != 'saved'} if observed else None


def control(a, source, data, tests, ref):
    live, first = resume(a.source, source, ref)
    opt = ss.slow_resume(live, first)
    shadow = deepcopy(live).requires_grad_(False)
    alarm = ma.Alarm()
    history = []
    for i, row in enumerate(data[source], 1):
        raw, values = tick(live, opt, shadow, row[None], 2048+i, alarm)
        history.append(values)
        if i == PREFIX:
            before = read_live(live, tests)
            state = snapshot(live, opt, shadow, 2048+i)
    assert i == ex.ROWS
    record = dict(first=check_alarm(history, alarm.first), before=before,
                  hashes=[te.model_hash(m) for m in (live, shadow)])
    slow.write_check(a.out, source+'-control', snapshot(live, opt, shadow, 2048+i),
                     dict(signals=np.asarray(history)), a.action=='verify')
    return record, state, history[:PREFIX]


def check_split(first, quiet):
    return bool(quiet and first and PREFIX < first['step'] <= PREFIX+32)


def detect(a, key, state, prefix, data, tests, control_first):
    alarm = ma.Alarm()
    for row in prefix:
        alarm.observe(row[1])
    (live, avg), (opt, _), _ = restore(state)
    avg.requires_grad_(False)
    trace, history, early = [], list(prefix), {}
    for i in range(1, 33):
        if alarm.first:
            break
        raw, values = tick(live, opt, avg, data[key[1]][i-1:i], state['step']+i, alarm)
        trace.append(raw)
        history.append(values)
        if i==8:
            early['8'] = read_live(live, tests)
    first = check_alarm(history, alarm.first)
    good = check_split(first, control_first is None)
    delay = len(trace) if good else 0
    info = dict(first=first, quiet=control_first is None, autonomous=good, delay=delay)
    if good:
        chosen = snapshot(live, opt, avg, state['step']+delay)
        assert first['step'] == PREFIX+delay
    else:
        chosen, early, trace = state, {}, []
    prior = (torch.stack(trace).cpu().numpy().astype(np.float64) if trace else
             np.empty((0, 128), dtype=np.float64))
    prior = prior.mean(1) / math.log(2)
    slow.write_check(a.out, key+'-fork', chosen, dict(signals=np.array(history), cost=prior),
                     a.action=='verify')
    return info, chosen, prior, early


def gain(before, after, source):
    return {k: before[k]['routed'] - v['routed'] for k, v in after.items()
            if k.endswith('-' + source)}


def decision(key, detection, arms, before):
    if any(str(POINTS[-1]) not in r['probes'] for r in arms.values()):
        return dict(passed=False, stopped=True)
    fixed, labeled, winner = [arms[k] for k in ARMS]
    old, new = key
    retained, learned = {}, {}
    for i in (str(NOVEL), str(POINTS[-1])):
        probes = winner['probes'][i]
        retained[i] = gain(probes, before, old)
        learned[i] = gain(probes, labeled['probes'][i], new)
    improvement = fixed['returns']-winner['returns']
    worst = max(max(row.values()) for group in (retained, learned) for row in group.values())
    qualified = improvement >= .03 and worst <= .03
    return dict(passed=qualified and detection['autonomous'], allocation_passed=qualified,
                stopped=False, familiar_cost=retained, novel_cost=learned,
                returns_gain=improvement)


def allocation(policy, source=None, old=None):
    if policy == 'winner':
        return None
    if policy == 'fixed':
        return 0
    assert policy == 'labeled' and source and old
    return int(source == old)


def run_arm(a, key, policy, state, prior, early, data, tests, before):
    nets, opts, steps = restore(state)
    delay = len(prior)
    assert steps == [2048+PREFIX+delay, 0]
    probes, counts, hashes = deepcopy(early), {}, {}
    traces, selected = [], []
    for i, (src, j) in enumerate(stream(key), 1):
        if i <= delay:
            continue
        who = allocation(policy, src, key[0]) if policy=='labeled' else allocation(policy)
        raw, branch = st.fit(nets, opts, steps, data[src][j:j+1], who)
        assert abs(opts[branch].param_groups[0]['lr']-.0001*min(1.,steps[branch]/64)) < 1e-12
        traces.append(raw)
        selected.append(branch)
        if i in POINTS:
            probes[str(i)] = st.readout(nets, tests)
            counts[str(i)] = list(steps)
            hashes[str(i)] = [te.model_hash(m) for m in nets]
            if i==NOVEL and min(gain(before, probes[str(i)], key[1]).values()) < .10:
                break
    n = i
    log = st.make_trace(torch.stack(traces), selected)
    if policy == 'winner':
        np.testing.assert_array_equal(log['choice'], log['best'])
    # The mixture begins on the first row *after* the alarm. Before it there is
    # a single forecast. A missing saved prediction is omitted from the array.
    log['total'] = np.r_[prior, log['routed']]
    log['source'] = np.array([k for k, j in stream(key)][:n])
    assert n==len(log['total']) and sum(steps)==2048+PREFIX+n
    for opt, step in zip(opts, steps):
        assert all(int(v['step'])==step for v in opt.state.values())
    end = [dict(model=m.state_dict(), opt=o.state_dict(), step=s)
           for m,o,s in zip(nets,opts,steps)]
    slow.write_check(a.out, key+'-'+policy, end, log, a.action=='verify')
    segments = {}
    for start, stop, name in [(delay, NOVEL, 'novel'), (NOVEL, n, 'return')]:
        if start >= stop:
            continue
        for src in key:
            mask = np.flatnonzero(log['source'][start:stop]==src)
            if len(mask):
                ids = start+mask-delay
                segments[name+'-'+src] = dict(rows=len(ids), saved=int(log['choice'][ids].sum()),
                       best_saved=int(log['best'][ids].sum()),
                       loss=float(log['routed'][ids].mean()))
    report = dict(steps=steps, probes=probes, counts=counts, hashes=hashes, traffic=segments,
                  acquired=gain(before, probes[str(NOVEL)], key[1]),
                  overall=float(log['total'].mean()), novel=float(log['total'][:NOVEL].mean()),
                  returns=float(log['total'][NOVEL:].mean()) if n>NOVEL else None)
    print(key, policy, n, report['novel'], report['returns'], segments, flush=True)
    return report, log


def experiment(a):
    te.configure()
    rows, tests, meta = ex.corpus()
    ref = json.loads((a.source/'summary.json').read_text())
    assert ref['data']==meta['base']
    data, tests = ({k: torch.tensor(v, dtype=torch.long, device='cuda') for k,v in d.items()}
                   for d in (rows, tests))
    if a.action=='run':
        if a.out.exists() and any(a.out.iterdir()):
            raise FileExistsError('Use an empty folder')
        a.out.mkdir(parents=True, exist_ok=True)
    result = dict(data=meta, controls={}, detections={}, arms={}, decisions={},
                  script=te.digest(Path(__file__).read_bytes()), torch=str(torch.__version__),
                  device=torch.cuda.get_device_name(), source=te.digest((a.source/'summary.json').read_bytes()))
    for key in ('SG','GS'):
        old = key[0]
        check, base, prefix = control(a, old, data, tests, ref)
        result['controls'][old] = check
        info, fork, prior, early = detect(a, key, base, prefix, data, tests, check['first'])
        print(key, info, flush=True)
        result['detections'][key] = info
        arms, logs = {}, {}
        for policy in ARMS:
            arms[policy], logs[policy] = run_arm(a, key, policy, fork, prior, early, data,
                                                 tests, check['before'])
        np.testing.assert_array_equal(logs['fixed']['total'][:NOVEL], logs['labeled']['total'][:NOVEL])
        assert arms['fixed']['hashes'][str(NOVEL)]==arms['labeled']['hashes'][str(NOVEL)]
        assert all(r['total'][len(prior)]==logs['fixed']['total'][len(prior)] for r in logs.values())
        result['arms'][key] = arms
        result['decisions'][key] = decision(key, info, arms, check['before'])
        print(key, result['decisions'][key], flush=True)
    result['passed'] = all(row['passed'] for row in result['decisions'].values())
    if a.action=='run':
        te.save_json(a.out, result)
    else:
        assert result==json.loads((a.out/'summary.json').read_text())


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    for key in ('source','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    args=cli.parse_args()
    if args.action=='page':
        from recruit_page import render
        render(args.out)
    else:
        experiment(args)
