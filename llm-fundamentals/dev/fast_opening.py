"""F00058. Ordinary rate from initialization until the learner detects a change."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

import cold_start as cold
from cold_start import te, ma, rc, slow, ROWS, WINDOW, POINTS


def online(live, opt, avg, row, t, alarm):
    _, values = rc.sv.update(live, opt, row, t)
    assert abs(opt.param_groups[0]['lr']-.001*min(1., t/64)) < 1e-12
    with torch.no_grad():
        torch._foreach_lerp_(list(avg.parameters()), list(live.parameters()), rc.RATE)
    alarm.observe(values[1])
    return values


def split(values, alarm):
    first = rc.check_alarm(values, alarm.first)
    if first:
        assert len(values)==first['step']
    if not first and len(values)<ROWS+WINDOW:
        return dict(autonomous=False, reason='stopped', delay=0, alarm=None)
    return dict(**cold.detect(first), alarm=first)


def recruit(a, key, seed, initial, tests, check):
    live = te.Model(200,0,seed).cuda()
    start = te.model_hash(live)
    opt = te.optimizer(live)
    avg = deepcopy(live).requires_grad_(False)
    values, probes, gains = [], {}, {}
    alarm = ma.Alarm()
    old, new = key
    seq = torch.cat((initial[old],initial[new][:WINDOW]))
    assert len(seq)==ROWS+WINDOW
    for t,row in enumerate(seq,1):
        values.append(online(live,opt,avg,row[None],t,alarm))
        if t in POINTS:
            tag = str(t)
            probes[tag] = rc.read_live(live,tests)
            gains[tag] = rc.gain(check['probes'][tag],probes[tag],old)
            print(key, 'first', t, gains[tag], flush=True)
            if cold.no_skill(t,probes[tag],old):
                break
        if alarm.first:
            break
    decision = split(values,alarm)
    log = np.asarray(values)
    assert log.shape==(t,2) and np.isfinite(log).all()
    state = rc.snapshot(live,opt,avg,t)
    slow.write_check(a.out,key+'-fork',state,dict(signals=log),a.action=='verify')
    metrics = dict(**decision,start=start,probes=probes,gains=gains,observed=t,
                   end=min(t,ROWS),parameters=sum(p.numel() for p in live.parameters()))
    print(key, 'split', decision, flush=True)
    if decision['autonomous']:
        assert state['step']==ROWS+decision['delay']
    return metrics, state, log[ROWS:,0]


def compare(a, key, info, state, prior, initial, fresh, tests):
    arms, logs = {}, {}
    if info['autonomous']:
        before = info['probes'][str(ROWS)]
        for mode in ('fixed','winner'):
            arms[mode],logs[mode] = cold.compete(a,key,mode,state,prior,initial,fresh,tests,
                                                 before,arms.get('fixed'))
        for col in ('routed','live','saved'):
            assert logs['fixed'][col][0]==logs['winner'][col][0]
        # At the first live update the restored optimizer receives the low rate.
        assert state['opt']['param_groups'][0]['lr']==.001
    return arms, cold.decision(info,arms)


def experiment(a):
    te.configure()
    seed = te.SEED
    source = (a.base/'summary.json').read_bytes()
    ref = json.loads(source)
    assert ref['script']==te.digest(Path(cold.__file__).read_bytes()) and ref['seed']==seed
    initial, fresh, tests, meta = cold.training(seed)
    assert ref['data']==meta
    if a.action=='run':
        if a.out.exists() and any(a.out.iterdir()):
            raise FileExistsError('Choose an empty folder')
        a.out.mkdir(parents=True,exist_ok=True)
    report = dict(arms={},decisions={},starts={},data=meta,seed=seed,torch=str(torch.__version__),
                  script=te.digest(Path(__file__).read_bytes()),device=torch.cuda.get_device_name(),
                  source=te.digest(source), fast=True)
    for key in ('SG','GS'):
        check = ref['starts'][key]
        info, state, prior = recruit(a,key,seed,initial,tests,check)
        assert info['start']==check['start'] and info['parameters']==check['parameters']
        report['starts'][key] = info
        arms, result = compare(a,key,info,state,prior,initial,fresh,tests)
        report['arms'][key],report['decisions'][key] = arms,result
        print(key,result,flush=True)
    report['passed'] = all(v['passed'] for v in report['decisions'].values())
    if a.action=='run':
        te.save_json(a.out,report)
    else:
        assert report==json.loads((a.out/'summary.json').read_text())


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    for flag in ('base','out'):
        cli.add_argument('--'+flag,type=Path,required=True)
    args=cli.parse_args()
    if args.action=='page':
        from cold_page import render
        render(args.out,'F00058')
    else:
        experiment(args)
