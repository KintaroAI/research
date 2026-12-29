"""F185. Supply local order before distant retrieval. Reuse the F184 optimizer and data."""
from contextlib import contextmanager
from pathlib import Path
import sys

import numpy as np
import torch

import search_bind as base
import search_records as records
import search_routes as audit
from crossed_graph import digest, write

SPEC=audit.HERE.parent/'tasks/00173-search-shift.json'
DELAYS=(1,2)
EXTRA=185004


def shift(x,delay):
    """Delay along time for [B,T,D] or [T,D], with a true zero boundary."""
    if delay not in DELAYS or x.ndim not in (2,3):
        raise ValueError('expected delay one or two, with a time and embedding dimension')
    previous=torch.cat([torch.zeros_like(x[...,:delay,:]),x[...,:-delay,:]],dim=-2)
    return x+.5*previous


def attach(model,delay):
    if model.embed._forward_hooks:
        raise ValueError('input hook already present')
    model.embed.register_forward_hook(lambda m,args,x:shift(x,delay))
    return model


@contextmanager
def shifted(delay):
    """Scope the F184 model factory to this input ablation in the current process."""
    factory=audit.frozen
    try:
        def build(archive,seed):
            return attach(factory(archive,seed),delay)
        audit.frozen=build
        yield
    finally:
        audit.frozen=factory


def restore(out,archive,seed,delay=1):
    with shifted(delay):
        return base.restore(out/str(delay),archive,seed)


def bind(cache,archive,prior):
    assert audit.load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    data,ident,val=base.bind(cache,archive)
    old=audit.load(prior/'verified.json')
    assert old['setup']==digest(prior/'setup.json')
    assert all(audit.load(prior/'setup.json')[k]==v for k,v in ident.items())
    for key,val0 in old['seeds'].items():
        assert digest(prior/f'bind-{key}.pt')==val0['sha'] and not val0['passed']
        assert digest(prior/f'train-{key}.npy')==val0['training']
        for mode,res in val0['report'].items():
            assert records.digest(np.load(prior/f'{key}-{mode}.npy'))==res['logits']
    fresh=records.probe(EXTRA)
    records.check_groups(fresh)
    suffix={row[1024:-3].tobytes() for x in data for row in x}
    added={row[1024:-3].tobytes() for row in fresh}
    assert len(added)==96 and suffix.isdisjoint(added)
    return data,fresh,dict(spec_sha256=digest(SPEC),base=ident,extra=records.digest(fresh),
                           prior=digest(prior/'verified.json'),code=digest(Path(__file__))),val


@torch.no_grad()
def arithmetic(model,delay,x):
    raw=model.embed.weight[x]
    ref=raw.clone()
    ref[:,delay:]+=.5*raw[:,:-delay]
    err=float(abs(model.embed(x)-ref).max())
    y=x.clone()
    y[:,1024:]=(y[:,1024:]+7)%256
    change=abs(model(x)-model(y))
    return err,float(change[:,:1024].max()),float(change[:,1024:].max())


def preflight(archive,data,val):
    inputs=base.array(data[0].reshape(-1,8,2049)[[0,480,960]])
    tests=[]
    for delay in DELAYS:
        with shifted(delay):
            for seed in base.SEEDS:
                m=audit.frozen(archive,seed)
                a=arithmetic(m,delay,inputs[0,:2,:-1])
                c=base.check_steps(archive,seed,val,inputs)
                print(delay,seed,'embedding, prefix, edit, old task bpb, loss, parameters, movement',a+c,flush=True)
                tests.append(a+c)
    err,future,change,loss,delta,weights,movement=np.asarray(tests).T
    assert max(err)<=1e-7 and max(future)<=.0001 and min(change)>.0001
    assert max(delta)<=.01 and max(weights)<=.0001 and min(movement)>.0001
    vals=[(0,2),(0,96),(max(err),4),(min(change),4),(min(movement),4),
          (max(delta),12),(max(weights),12),(0,12),(max(future),4)]
    spec=audit.load(SPEC)
    return [dict(metric=g['metric'],group=g['group'],value=float(v),count=n)
        for g,(v,n) in zip(spec['input']+spec['control']+spec['measurement'],vals,strict=True)]


def score(out,seed,model,fresh,verify):
    labels=records.check_groups(fresh)
    extra={}
    for mode in ('Full','Erased','Local'):
        z=base.scores(model,fresh,mode)
        p=out/f'extra-{seed}-{mode}.npy'
        if verify:
            np.testing.assert_array_equal(z,np.load(p))
        else:
            np.save(p,z)
        extra[mode]=base.readout(z,labels)
        if mode!='Full':
            np.testing.assert_array_equal(z.reshape(96,4,256)[:,:2],z.reshape(96,4,256)[:,2:])
    print(seed,'extra',extra['Full']['bands'],extra['Full']['whole'],flush=True)
    return extra


def changes(out,seed,x,prefix):
    z=np.load(out/f'{prefix}{seed}-Full.npy').argmax(-1)
    return dict(query=int((z[::2]!=z[1::2]).sum()),
                value=int((z.reshape(-1,4)[:,:2]!=z.reshape(-1,4)[:,2:]).sum()),
                both=int((z==x[:,-1]).reshape(-1,2).all(-1).sum()))


def run_delay(out,archive,delay,data,fresh,verify):
    folder=out/str(delay)
    folder.mkdir(exist_ok=True)
    results={}
    with shifted(delay):
        for seed in base.SEEDS:
            rec=base.trial(folder,archive,data,seed,verify)
            extra=score(folder,seed,base.restore(folder,archive,seed),fresh,verify)
            qualified=(rec['passed'] and extra['Full']['passed'] and
                       extra['Local']['whole']==extra['Erased']['whole']==0)
            results[str(seed)]=dict(rec,extra=extra,qualified=qualified,
                 paired=changes(folder,seed,data[2],''),paired_extra=changes(folder,seed,fresh,'extra-'))
    f=folder/'scores.json'
    if verify:
        assert audit.load(f)['seeds']==results
    else:
        write(f,dict(seeds=results))
    return results


def decision(results):
    tests={}
    for s in map(str,base.SEEDS):
        a,b=[results[str(i)][s] for i in DELAYS]
        delta=[a[name]['Full']['whole']-b[name]['Full']['whole'] for name in ('report','extra')]
        tests[s]=dict(groups=delta,passed=a['qualified'] and min(delta)>=20)
    return tests,('negative','inconclusive','success')[sum(v['passed'] for v in tests.values())]


def main(mode,out,cache,archive,prior):
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    torch.use_deterministic_algorithms(True)
    data,fresh,meta,val=bind(cache,archive,prior)
    out.mkdir(exist_ok=True,parents=True)
    f=out/'setup.json'
    if mode=='preflight':
        write(f,dict(meta,observations=preflight(archive,data,val)))
        return
    verify=mode=='verify'
    assert mode in ('run','verify') and all(audit.load(f)[k]==v for k,v in meta.items())
    results={}
    for delay in DELAYS:
        print('delay',delay,flush=True)
        results[str(delay)]=run_delay(out,archive,delay,data,fresh,verify)
    tests,status=decision(results)
    obj=dict(setup=digest(f),results=results,tests=tests,decision=status)
    if verify:
        assert obj==audit.load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),obj)
    print(mode,status)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
