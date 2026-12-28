"""F128. Rebuild both initializations. Audit every trajectory from its saved predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import verify_rolling_loss as v
from verify_rolling_loss import (END, SIZE, ARMS, ALERTS, archive, digest, read, load, identical,
                                 losses, fingerprint, teach, past, sample, Model)

SEEDS={'02':2702,'03':2703}
PINS={
    'pretrain':'7b730dc12670f0c0c92102155bf0425c41c7bfaa1b63f5707a26dc54a7e0efa9',
    'Fresh':'402686dfc71fcc87a39b85d488867617fba07749fb608fab6277f51b01997619',
    'Control':'500e4553947c2ec07ef9a9d04b5c7fe9a7ef3d1f804d25c80fbcc1bffe3fa133',
    'tests':'9c4c70cfe9702aa8fe3ac9522ca193ddbf8f4a72d788fb87ac4d4d2b61c533c4',
    'fresh_labels':'8f87dec209d373d6e2d677772b8ed23e57f6795932372ea3ae40d198f35e093a',
}


def inputs(base,prior,root):
    data=archive(root/'data.npz')
    assert {k:digest(a) for k,a in data.items()}==PINS
    assert read(root/'data.json')==dict(seeds=SEEDS,sha256=PINS)
    with np.load(base/'data.npz') as z:
        identical(data['pretrain'],z['train'][:32768],'pretraining')
    with np.load(prior/'data.npz') as z:
        for k in ('tests','Fresh','Control','fresh_labels'):
            identical(data[k],z[k],k)
    expected=np.zeros(END,bool)
    expected[4068:12260]=data['fresh_labels'][:8192]
    identical(np.any(data['Fresh']!=data['Control'],axis=1),expected,'paired replacements')
    # Independent scan. A 48-byte fragment in a different row is forbidden.
    pre=data['pretrain']
    assert pre.shape==(32768,129) and pre.dtype==np.uint8
    for name in ('Fresh','Control'):
        seen={}
        rows=np.vstack((pre,data[name],data['tests']))
        for i,row in enumerate(rows):
            s=row.tobytes()
            for j in range(len(s)-47):
                assert seen.setdefault(s[j:j+48],i)==i,(name,i,j)
        del seen
    return data


def origin(root,key):
    return root/'initial'/key/'Early'/'Single'


def initial(root,key,data,revisions):
    folder=origin(root,key)
    state=read(folder/'state.json')
    assert state['seed']==SEEDS[key]
    revisions.add((state['source'],state['torch']))
    fresh=Model(200,0,SEEDS[key])
    before=load(folder/'untrained.pt')
    assert list(fresh.state_dict())==list(before)
    for name,p in fresh.state_dict().items():
        identical(before[name].numpy(),p.numpy(),name)
    raw=losses(np.load(folder/'costs.npy'),(32768,128))
    sample(fresh,data['pretrain'][:1],raw[:1],key+' initial')
    stamps=[]
    for t in (1,4096,16384,32768):
        path=folder/('00000.pt' if t==32768 else f'warm_{t:05}.pt')
        snap=load(path)
        stamp=fingerprint(snap)
        assert stamp['steps']==[t]
        stamps.append(teach.one(stamp,0))
        if t<32768:
            fresh.load_state_dict(snap[0]['model'])
            sample(fresh,data['pretrain'][t:t+1],raw[t:t+1],f'{key} step {t}')
    assert all(len(set(x))==4 for x in zip(*stamps))
    assert state['fingerprints']=={'0':stamp}
    print(key,'new initialization and 32768 story-only steps checked',flush=True)
    return stamps[-1]


def inspect(folder,order,name,arm,data,revisions,start):
    values=archive(folder/'trace.npz')
    raw,writes=values['online'],values['updates']
    t,alerts,checks,copies=v.trace(arm,values)
    meta,hashes=v.manifest(folder,order,name,arm)
    revisions.add((meta['source'],meta['torch']))
    assert (meta['trigger'],meta['alerts'],meta['checks'])==(t,alerts,checks)
    held,probes={},{}
    regions=dict(story=np.arange(506),play=np.arange(506,1012))
    for n in v.points(name):
        both=t is not None and t<=n
        held[n]=losses(np.load(folder/f'test_{n:05}.npy'),(1012,128,1+int(both)))
        probes[str(n)]=past.evaluate(held[n],regions,0 if both else None)
    if t==0:
        identical(held[0][:,:,0],held[0][:,:,1],'opening probes')
        identical(raw[0,:,0],raw[0,:,1],'opening forecasts')
    series=v.clocks(start,meta,hashes,writes,copies,held)
    v.samples(folder,t,raw,data[name],data['tests'],held)
    live=past.evaluate(raw,v.periods(name,data['fresh_labels']),t,writes)
    no_trials=np.zeros(END,bool)
    cost=past.charge(t,no_trials,copies,writes,SIZE)
    cost['checks']=checks
    assert cost['targets']==np.count_nonzero(raw>=0)
    records=dict(raw=raw,checked=no_trials,updates=writes,trigger=t,series=series,held=held)
    scores=dict(trigger=t,alerts=alerts,probes=probes,online=live,cost=cost)
    print(order,name,arm,'trigger',t,'targets',cost['targets'],'verified',flush=True)
    return scores,records


def verify(base,prior,out):
    data=inputs(base,prior,out)
    revisions=set()
    choices,labels,quiet,cases={}, {}, {}, {}
    origins=[]
    for order in SEEDS:
        history={}
        start=initial(out,order,data,revisions)
        origins.append(start)
        monitor,history['Control','Monitor']=inspect(
            out/order/'Control'/'Monitor',order,'Control','Monitor',data,revisions,start)
        control={rule:monitor['alerts'].get(rule) for rule in ALERTS}
        quiet[order]=dict(Control=control)
        scores={}
        for arm in ARMS:
            scores[arm],history['Fresh',arm]=inspect(
                out/order/'Fresh'/arm,order,'Fresh',arm,data,revisions,start)
        assert v.scans(history['Fresh','Single']['raw'])=={r:scores[r]['trigger'] for r in ALERTS}
        key=order+'/Fresh'
        labels[key]=''.join('1' if flag else '0' for flag in data['fresh_labels'])
        choices[key]={k:''.join(map(str,history['Fresh',k]['updates'])) for k in ARMS}
        verdict=v.decisions(scores,control,4068)
        cases[key]=dict(offset=4068,arms=scores,gates=verdict)
        past.common_history(history,data)
        print(key,'crossings and outcomes',control,verdict,flush=True)
    assert len(revisions)==1 and origins[0][1]!=origins[1][1] and origins[0][2]!=origins[1][2]
    summary=read(out/'summary.json')
    teach.progress.exact_fields(summary,dict(plain=quiet,cases=cases),'F128')
    content=json.dumps(dict(result=summary,choices=choices,labels=labels),allow_nan=False)
    assert (out/'comparison.html').read_text().count(content)==1
    print('Verified new starts, training, histories, optimizer states, decisions, scores and viewer.')


def compare(left,right):
    assert left.resolve()!=right.resolve()
    past.same_archive(left/'data.npz',right/'data.npz',tuple(PINS))
    for order in SEEDS:
        a,b=(origin(r,order) for r in (left,right))
        for k in ('costs.npy','state.json'):
            assert (a/k).read_bytes()==(b/k).read_bytes()
        x,y=map(load,(a/'untrained.pt',b/'untrained.pt'))
        assert set(x)==set(y)
        for k in x:
            identical(x[k].numpy(),y[k].numpy(),k)
        for p in sorted(a.glob('*.pt')):
            if p.name!='untrained.pt':
                assert fingerprint(load(p))==fingerprint(load(b/p.name))
        for name in ('Fresh','Control'):
            for arm in v.runs(name):
                a,b=(r/order/name/arm for r in (left,right))
                assert v.manifest(a,order,name,arm)==v.manifest(b,order,name,arm)
                past.same_archive(a/'trace.npz',b/'trace.npz',('online','updates'))
                for p in sorted(a.glob('*.npy')):
                    identical(np.load(p),np.load(b/p.name),p.name)
            print(order,name,'exact repeat including initial training and all checkpoints')
    for k in ('summary.json','data.json','comparison.html'):
        assert (left/k).read_bytes()==(right/k).read_bytes()


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Require assertions')
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare',action='store_true')
    parser.add_argument('paths',type=Path,nargs='+')
    args=parser.parse_args()
    (compare if args.compare else verify)(*args.paths)
