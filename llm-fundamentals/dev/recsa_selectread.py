"""F573. Execute conditional Shared reads at fixed Mix retrieval."""
from pathlib import Path
import sys

import numpy as np
import torch

import recsa_selectread_data as data
import recsa_selectread_read as read
from recsa_selectread_stats import measure
from recsa_sharedprice_read import shared
from recsa_utility import save
from subword_common import digest,fingerprint,load,observations,write

eq,close = data.eq,data.close


def consistent(z,base):
    for key in ('read','observed','reference'):
        eq(z[key],base[key])
    close(z['w'],base['w'])
    close(z['cost'],base['cost'])


def subset(z,ix):
    return {k:v[ix] for k,v in z.items() if k!='counts'}


def qualify(cfg,models,a,full):
    from test_recsa_selectread import checks
    checks()
    cfg['pilot'] = []
    for i in (0,3072):
        ix = slice(i,i+64)
        q,y,records,cos = read.inputs(a,ix)
        both,first = [read.batch(models,q,y,records,cos,np.full(64,f)) for f in (True,False)]
        consistent(both,subset(full,ix))
        simple = shared(*models,'Cosine',q,y,np.repeat(records[:,:1],2,1),np.repeat(cos[:,:1],2,1))
        consistent(first,simple)
        altered = records.copy()
        altered[:,1] = (altered[:,1]+1)%10000
        view = read.batch(models,q,y,altered,cos*np.array([1,-1]),np.zeros(64,bool))
        consistent(view,first)
        changed = y.copy()
        changed[:,16:] = (changed[:,16:]+1)%10000
        tested = read.batch(models,q,changed,records,cos,np.ones(64,bool))
        for k in ('observed','reference','w'):
            eq(tested[k],both[k])
        for k in ('read','cost'):
            eq(tested[k][...,:16],both[k][...,:16])
            assert not np.array_equal(tested[k][...,16:],both[k][...,16:])
        proof = []
        for n,padded in ((0,0),(1,32),(32,32),(33,64)):
            mask = np.arange(64)<n
            z = read.batch(models,q,y,records,cos,mask)
            eq(z['counts'],[n,padded,*read.charge(64,padded)])
            consistent(subset(z,mask),subset(both,mask))
            consistent(subset(z,~mask),subset(first,~mask))
            proof.append(z['counts'].tolist())
        cfg['pilot'].append(dict(first=fingerprint(first['cost']),both=fingerprint(both['cost']),
                                 changed=fingerprint(tested['cost']),proof=proof))
    cfg['observations']=observations(data.SPEC,dict(archives=(0,len(cfg['archives'])),panels=(0,2),
        both=(0,128),first=(0,128),damage=(0,2),work=(0,4),decision=(0,4)))
    print('Matched both banks on each padding boundary, altered futures and unused candidates.')


def study(out,models,a,full,verify):
    masks = read.route(a['gap'])
    traces = {}
    raw = {k:a[k] for k in ('pairs','choice','gap','hit','cosine')}
    errors = {}
    for name,take in masks.items():
        blocks = []
        for i in range(0,len(take),64):
            ix = slice(i,i+64)
            blocks.append(read.batch(models,*read.inputs(a,ix),take[ix]))
        z = traces[name] = {k:(np.stack if k=='counts' else np.concatenate)([b[k] for b in blocks])
                            for k in blocks[0]}
        if name=='Both':
            consistent(z,full)
            expected = a['both']
        else:
            consistent(subset(z,take),subset(traces['Both'],take))
            consistent(subset(z,~take),subset(traces['First'],~take))
            expected = np.where(take[:,None],a['both'],traces['First']['cost'])
        for k in ('counts','w','cost'):
            raw[name+'_'+k]=z[k]
        raw[name+'_take'] = take
        close(z['cost'],expected)
        errors[name] = float(np.max(np.abs(z['cost']-expected)))
        print(name,'physically read',int(take.sum()),'second passages before padding',flush=True)
    h = save(out/'trace.npz',raw,verify)
    return dict(raw=dict(trace=h),deviation=errors,**measure(a,masks,traces))


@torch.no_grad()
def main(mode,out,root):
    cfg,models,a,full = data.setup(root)
    gate = out/'setup.json'
    if mode=='preflight':
        qualify(cfg,models,a,full)
        assert cfg['frozen']==data.frozen(models)
        out.mkdir(parents=True,exist_ok=True)
        write(gate,cfg)
        return
    approved=load(gate)
    assert all(approved[k]==v for k,v in cfg.items())
    assert all(t['value']==0 for t in approved['observations'])
    verify = mode=='verify'
    result = study(out,models,a,full,verify)
    result['setup'] = digest(gate)
    assert cfg['frozen']==data.frozen(models)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print('F573',result['status'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
