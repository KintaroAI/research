"""F546. One causal pass per forecast, including every visible likelihood check."""
from pathlib import Path
import sys

import numpy as np
import torch

import recsa_sharedprice_data as data
import recsa_sharedprice_read as read
import recsa_sharedprice_stats as stats
import recsa_sharedprice_time as timing
from recsa_utility import save
from subword_common import digest,fingerprint,load,observations,write

eq = np.testing.assert_array_equal


def causal(models,name,trace,q,y,records,cos):
    changed = (y+117)%10000
    offsets = np.arange(len(y))%32
    prefix = np.arange(32)[None,:]<offsets[:,None]
    other = np.where(prefix,y,changed)
    for target in (changed,other):
        check = read.run(models,name,q,target,records,cos)
        for k in ('observed','reference','w'):
            if k in trace:
                eq(check[k],trace[k])
        if target is other:
            eq(check['cost'][prefix],trace['cost'][prefix])
            if 'read' in trace:
                eq(check['read'].transpose(0,2,1)[prefix],trace['read'].transpose(0,2,1)[prefix])
            if 'gate' in trace:
                eq(check['gate'][prefix],trace['gate'][prefix])
        assert (check['cost'] != trace['cost']).any()


def qualify(cfg,paths,models,a):
    from test_recsa_sharedprice import checks
    checks()
    timing.qualify(a,paths[478],models[1])
    ix = np.r_[0:32,3072:3104]
    q,y,records,cos = data.given(a,ix)
    traces = {}
    for name in read.NAMES:
        z = traces[name] = read.run(models,name,q,y,records,cos,count=True)
        data.check(a,ix,name,z)
        causal(models,name,z,q,y,records,cos)
        print(name,'matched pilot references, work and prefix checks.',flush=True)
    # Hold the similarities fixed while testing which passage words enter the price.
    altered = records.copy()
    altered[:,:,:64] = (altered[:,:,:64]+31)%10000
    for name in ('Three','Shared','Tail'):
        probe = read.run(models,name,q,y,altered,cos)
        if name == 'Shared':
            assert (traces[name]['observed'] != probe['observed']).any()
        else:
            eq(traces[name]['observed'],probe['observed'])
        if name == 'Tail':
            eq(traces[name]['read'],probe['read'])
    # Replacing the final visible tile cannot alter earlier prompt prices.
    broken = q.copy()
    broken[:,64:] = (broken[:,64:]+51)%10000
    for name in ('Shared','Tail'):
        probe = read.run(models,name,broken,y,records,cos)
        for key in ('reference','observed'):
            eq(traces[name][key][...,:-32],probe[key][...,:-32])
            assert (traces[name][key][...,-32:] != probe[key][...,-32:]).any()
    swap = read.run(models,'Shared',q,y,records[:,::-1],cos[:,::-1])
    eq(swap['observed'],traces['Shared']['observed'][:,::-1])
    np.testing.assert_allclose(swap['cost'],traces['Shared']['cost'],atol=2.e-11,rtol=0)
    idx = np.arange(len(q))
    pick = cos.argmax(1)
    eq(traces['Shared']['observed'][idx,pick],traces['Cosine']['observed'][:,0])
    eq(traces['Shared']['reference'],traces['Tail']['reference'])
    cfg.update(pilot=dict(supplied=float((a['suffix']-a['located']).mean()),
               drift=stats.drift(traces['Three'],traces['Shared']),
               pointer=fingerprint(traces['Pointer']['cost'])))
    cfg['observations'] = observations(data.SPEC,dict(archives=(0,len(paths)),stories=(0,3072),
        causal=(0,len(y)),pricing=(0,len(y)),baselines=(0,len(y)),search=(0,128),
        resources=(0,len(read.NAMES)),paired=(0,4)))


def study(out,paths,models,a,verify):
    traces,hashes = {},{}
    inputs = data.given(a)
    for name in read.NAMES:
        z = traces[name] = read.run(models,name,*inputs,count=True)
        data.check(a,slice(None),name,z)
        hashes[name] = save(out/(name+'.npz'),z,verify)
        print('Scored',name,flush=True)
    controls = read.controls(traces)
    hashes['controls'] = save(out/'controls.npz',controls,verify)
    path = out/'timings.json'
    if not verify:
        write(path,timing.benchmark(a,paths[478],models,traces))
    times = timing.summarize(load(path))
    result = stats.report(a,traces,controls)
    decision = stats.decision(result['arms'],result['effects'],times)
    return dict(raw=hashes,timing=times,time_sha=digest(path),**result,**decision)


@torch.no_grad()
def main(mode,out,root):
    out.mkdir(parents=True,exist_ok=True)
    cfg,paths,models,a = data.setup(root)
    cfg['work'] = {k:list(v) for k,v in read.WORK.items()}
    setup = out/'setup.json'
    if mode == 'preflight':
        qualify(cfg,paths,models,a)
        assert data.frozen(models) == cfg['frozen']
        write(setup,cfg)
        return
    old = load(setup)
    assert all(old[k] == v for k,v in cfg.items()) and all(v['value']==0 for v in old['observations'])
    result = study(out,paths,models,a,mode=='verify')
    result['setup'] = digest(setup)
    assert data.frozen(models) == cfg['frozen']
    if mode == 'verify':
        assert result == load(out/'scores.json')
    write(out/('verified.json' if mode=='verify' else 'scores.json'),result)
    print('F546 quality, safety, timings',result['quality'],result['safety'],result['speed'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
