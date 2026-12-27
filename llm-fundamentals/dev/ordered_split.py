"""F00072. Recruit a learner from a persistent input change in document order."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

import local_split as pilot
import persistent_change as pc
from local_split import te, ma, rc, slow, cold, fast, ROWS, POINTS

RULE = 'All'
WINDOW = pc.bc.TAIL


def ordered():
    train, _, base = pc.text.corpora()
    source, schedule = pc.bc.f60.batches(train, None)
    fresh, tests, meta = cold.ex.corpus()
    assert base == meta['base']
    meta['schedule'] = {k:schedule[k] for k in 'SG'}
    initial = {k:source[k] for k in 'SG'}
    for k,r in initial.items():
        assert r.shape == (ROWS,129) and np.array_equal(r[1:,0], r[:-1,-1])
        assert train[k] == r[0,:1].tobytes()+r[:,1:].tobytes()
    groups = [{k:torch.tensor(v,device='cuda',dtype=torch.long) for k,v in data.items()}
              for data in (initial,fresh,tests)]
    return *groups, meta


def confirm(rows,detector,gains,counters,folder,key,control):
    case=control['cases'][key]
    entry=case[RULE]
    assert te.digest(rows.tobytes()) == case['chain']
    assert detector.base.threshold[0]==entry['limit']
    assert detector.first==entry['first'] and detector.t==len(gains)==len(counters)
    assert detector.t==detector.first and entry['passed']
    assert entry['start']>ROWS and entry['delay']<=WINDOW
    with np.load(folder/'scores.npz') as z:
        for label,values in [('scores',gains),('streaks',counters)]:
            ref=z['ordered-'+key+'-'+label][:len(gains),0]
            np.testing.assert_array_equal(ref,values)
    return dict(autonomous=True,reason='detected',delay=detector.t-ROWS,
                alarm=dict(step=detector.t,actual=gains[-1],limit=entry['limit'],
                           longest=entry['longest_before'],streak=counters[-1]))


def opening(a,key,initial,tests,ref,control,seed):
    net=te.Model(200,0,seed).cuda()
    opt=te.optimizer(net)
    avg=deepcopy(net).requires_grad_(False)
    start=te.model_hash(net)
    if seed==ref['seed']:
        assert start==ref['starts'][key]['start']
    alarm=pc.Alarm(RULE)
    other=ma.Alarm()  # Diagnostics only, as in F00064.
    scores,gains,counters,probes=[],[],[],{}
    seq=torch.cat([initial[key[0]],initial[key[1]][:WINDOW]])
    rows=seq.cpu().numpy().astype(np.uint8)
    for t,row in enumerate(seq,1):
        scores.append(fast.online(net,opt,avg,row[None],t,other))
        parts=alarm.observe(rows[t-1])
        gains.append(float(pc.bc.scores(parts)[0]))
        counters.append(int(alarm.streak[0]))
        if t in POINTS:
            probes[str(t)]=rc.read_live(net,tests)
            print(key,'first',t,probes[str(t)]['old-'+key[0]],flush=True)
            if cold.no_skill(t,probes[str(t)],key[0]):
                break
        if alarm.first is not None:
            break
    if t<ROWS and alarm.first is None:
        decision=dict(autonomous=False,reason='stopped',delay=0,alarm=None)
    else:
        decision=confirm(rows,alarm,gains,counters,a.alarm,key,control)
    log=np.asarray(scores)
    assert log.shape==(t,2) and np.isfinite(log).all()
    state=rc.snapshot(net,opt,avg,t)
    slow.write_check(a.out,key+'-fork',state,dict(signals=log,local=np.asarray(gains),
                     streaks=np.asarray(counters)),a.action=='verify')
    price=rc.st.readout((net,avg),tests)
    metrics=dict(**decision,probes=probes,at_split=price,start=start,observed=t,end=min(t,ROWS),
                 parameters=sum(p.numel() for p in net.parameters()))
    print(key,'split',decision,'familiar',price['old-'+key[0]],flush=True)
    return metrics,state,log[ROWS:,0]


def validate(ref,alarm,meta):
    assert ref['passed'] and ref['script']==te.digest(Path(pilot.__file__).read_bytes())
    assert alarm['script']==te.digest(Path(pc.__file__).read_bytes())
    assert alarm['recommended']==RULE and alarm['passed'][RULE]
    assert alarm['data']==meta['base']
    for part in ('base','raw','shuffled'):
        assert meta[part]==ref['data'][part]
    control=alarm['stages']['ordered']
    for k in 'SG':
        assert meta['schedule'][k]==control['order'][k]!=ref['data']['schedule'][k]
    return control


def experiment(a,seed=te.SEED):
    te.configure()
    initial,fresh,tests,meta=ordered()
    src=(a.base/'summary.json').read_bytes()
    previous=(a.alarm/'summary.json').read_bytes()
    ref=json.loads(src)
    control=validate(ref,json.loads(previous),meta)
    if a.action=='run':
        a.out.mkdir(exist_ok=True,parents=True)
        if any(a.out.iterdir()):
            raise FileExistsError('Choose an empty folder')
    report=dict(script=te.digest(Path(__file__).read_bytes()),seed=seed,schedule='ordered',
                source=te.digest(src),alarm_source=te.digest(previous),data=meta,
                torch=str(torch.__version__),device=torch.cuda.get_device_name(),rule=RULE,
                starts={},arms={},allocation={},decisions={})
    for key in ('SG','GS'):
        first,state,prior=opening(a,key,initial,tests,ref,control,seed)
        arms,decision=fast.compare(a,key,first,state,prior,initial,fresh,tests)
        report['starts'][key]=first
        report['arms'][key]=arms
        report['decisions'][key]=decision
        report['allocation'][key]={k:pilot.allocation(key,v) for k,v in arms.items()}
        print(key,decision,report['allocation'][key],flush=True)
    assert report['starts']['GS']['start']==report['starts']['SG']['start']
    report['passed']=all(d['passed'] for d in report['decisions'].values())
    if a.action=='run':
        te.save_json(a.out,report)
    else:
        assert report==json.loads((a.out/'summary.json').read_text())


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    for field in ('out','base','alarm'):
        cli.add_argument('--'+field,type=Path,required=True)
    args=cli.parse_args()
    if args.action=='page':
        from split_page import render
        render(args.out,'F00072')
    else:
        experiment(args)
