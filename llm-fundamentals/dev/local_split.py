"""F00064. Let local next-character statistics decide when to recruit a Transformer."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

import fast_opening as fast
import longer_comparison as local
from fast_opening import te, ma, rc, slow, cold, ROWS, POINTS, WINDOW


def timing(values, alarm):
    readings=np.array(values)
    crossings=np.flatnonzero(readings>local.short.THRESHOLD)
    first=int(crossings[0])+1 if len(crossings) else None
    assert first==alarm.first and len(values)==alarm.t
    if first:
        assert first==len(values)
        event=dict(step=first,actual=float(readings[-1]),limit=local.short.THRESHOLD)
    else:
        event=None
    return dict(**cold.detect(event),alarm=event)


def verify_traffic(folder, group, key, log, meta, decision, result):
    assert meta['schedule']=={k:group['order'][k] for k in key}
    label=result['schedule']+'-'+key
    assert group['cases'][label+'-0']['current']['first']==decision['alarm']['step']
    with np.load(folder/'scores.npz') as z:
        expected=np.concatenate((z[label+'-prefix'],z[label+'-0']))
    np.testing.assert_array_equal(log,expected[:len(log)].max(1))


def compatible_start(a,key,header,model,tests,signals):
    assert model==header['start']
    with np.load(a.base/(key+'-fork.npz')) as z:
        reference=z['signals']
        n=min(len(reference),len(signals))
        assert n>=ROWS
        np.testing.assert_array_equal(reference[:n],signals[:n])
    assert tests==header['probes']


def opening(a, key, seed, initial, tests, ref, group, meta, report):
    net=te.Model(200,0,seed).cuda()
    opt=te.optimizer(net)
    avg=deepcopy(net).requires_grad_(False)
    start=te.model_hash(net)
    baseline=ma.Alarm()  # For diagnosing the overlap with F00058 only.
    alarm=local.Alarm()
    scores, gains, tests_at=[],[],{}
    old,new=key
    seq=torch.cat((initial[old],initial[new][:WINDOW]))
    observed=seq.detach().cpu().numpy().astype(np.uint8)
    assert len(seq)==ROWS+WINDOW and observed.shape==(len(seq),129)
    for t, row in enumerate(seq,1):
        scores.append(fast.online(net,opt,avg,row[None],t,baseline))
        gains.append(alarm.observe(observed[t-1]))
        if t in POINTS:
            tests_at[str(t)]=rc.read_live(net,tests)
            print(key,'first',t,tests_at[str(t)]['old-'+old],flush=True)
            if cold.no_skill(t,tests_at[str(t)],old):
                break
        if alarm.first:
            break
    decision=timing(gains,alarm)
    if not alarm.first and t<ROWS+WINDOW:
        decision['reason']='stopped'
    log=np.asarray(scores)
    assert log.shape==(t,2) and np.isfinite(log).all()
    if seed==te.SEED and t>=ROWS:
        compatible_start(a,key,ref['starts'][key],start,tests_at,log)
    if decision['autonomous']:
        verify_traffic(a.alarm,group,key,gains,meta,decision,report)
    state=rc.snapshot(net,opt,avg,t)
    slow.write_check(a.out,key+'-fork',state,dict(signals=log,local=np.asarray(gains)),a.action=='verify')
    pricing=rc.st.readout((net,avg),tests)
    metrics=dict(**decision,probes=tests_at,at_split=pricing,start=start,
                 parameters=sum(p.numel() for p in net.parameters()),observed=t,end=min(t,ROWS),
                 scalar=rc.check_alarm(log,baseline.first))
    print(key,'split',decision,'familiar',pricing['old-'+old],flush=True)
    return metrics,state,log[ROWS:,0]


def allocation(key,arm):
    if 'visits' not in arm:
        return {}
    return {k:dict(saved=sum(v['saved_updates'] for v in arm['visits'][i::2]),
                   score=float(np.mean([v['routed'] for v in arm['visits'][i::2]])))
            for i,k in enumerate(key)}


def experiment(a,seed=te.SEED,schedule='original'):
    te.configure()
    initial,fresh,tests,meta=cold.training(seed)
    before=(a.base/'summary.json').read_bytes()
    ref=json.loads(before)
    assert ref['script']==te.digest(Path(fast.__file__).read_bytes())
    if seed==te.SEED:
        assert meta==ref['data']
    else:
        assert meta['base']==ref['data']['base']
    records=(a.alarm/'summary.json').read_bytes()
    alarm=json.loads(records)
    assert alarm['passed'] and alarm['script']==te.digest(Path(local.__file__).read_bytes())
    group=alarm['stages'][schedule]
    assert group['passed'] and group['seed']==seed
    if a.action=='run':
        a.out.mkdir(parents=True,exist_ok=True)
        if any(a.out.iterdir()):
            raise FileExistsError('Choose an empty folder')
    result=dict(script=te.digest(Path(__file__).read_bytes()),seed=seed,schedule=schedule,
                source=te.digest(before),alarm_source=te.digest(records),data=meta,
                torch=str(torch.__version__),device=torch.cuda.get_device_name(),
                arms={},decisions={},starts={},allocation={})
    for key in ('SG','GS'):
        first,state,prior=opening(a,key,seed,initial,tests,ref,group,meta,result)
        arms,decision=fast.compare(a,key,first,state,prior,initial,fresh,tests)
        result['starts'][key]=first
        result['arms'][key]=arms
        result['decisions'][key]=decision
        result['allocation'][key]={k:allocation(key,v) for k,v in arms.items()}
        print(key,decision,result['allocation'][key],flush=True)
    assert result['starts']['SG']['start']==result['starts']['GS']['start']
    result['passed']=all(d['passed'] for d in result['decisions'].values())
    if a.action=='run':
        te.save_json(a.out,result)
    else:
        assert result==json.loads((a.out/'summary.json').read_text())


def arguments():
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    for flag in ('base','alarm','out'):
        cli.add_argument('--'+flag,type=Path,required=True)
    return cli.parse_args()


if __name__=='__main__':
    args=arguments()
    if args.action=='page':
        from split_page import render
        render(args.out)
    else:
        experiment(args)
