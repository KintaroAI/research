"""F576. Train a gate on F478 and execute its compacted readings on F542."""
from pathlib import Path
import sys

import numpy as np
import torch

import recsa_secondvalue_data as data
import recsa_secondvalue_model as model
import recsa_secondvalue_read as read
from recsa_secondvalue_stats import compare
from recsa_selectread import consistent,subset
from recsa_utility import save
from subword_common import digest,fingerprint,load,observations,write

eq,close = data.eq,data.close


def qualify(cfg,models,train,a,full,anchor):
    from test_recsa_secondvalue import checks
    checks()
    rng = np.random.default_rng(5762)
    synthetic = model.fit(rng.normal(size=(128,15)),rng.normal(size=128),rng.random(128)>.5)
    cfg['pilot'] = []
    for p in (train,a):
        for i in (0,3072):
            ix = slice(i,i+64)
            q,y,records,cos,scores = read.given(p,ix)
            first,both,visible = [read.batch(models,k,q,y,records,cos,scores,synthetic)
                                  for k in ('First','Both','Visible')]
            close(both['cost'],p['both'][ix])
            eq(first['read'][:,0],p['recent'][ix])
            if p is a:
                consistent(both,subset(full,ix))
                close(first['cost'],anchor['First_cost'][ix])
                close(first['w'],anchor['First_w'][ix])
            mask = visible['take']
            eq(visible['counts'],[32,32,32608,18432])
            consistent(subset(visible,mask),subset(both,mask))
            consistent(subset(visible,~mask),subset(first,~mask))
            altered = records.copy()
            altered[:,1] = (altered[:,1]+1)%10000
            future = (y+1)%10000
            z = read.batch(models,'Visible',q,future,altered,cos,scores,synthetic)
            for k in ('score','take','reference'):
                eq(z[k],visible[k])
            eq(z['observed'][:,0],visible['observed'][:,0])
            assert not np.array_equal(z['cost'],visible['cost'])
            eq(z['observed'][~mask],visible['observed'][~mask])
            broken = np.roll(scores,1,axis=0)
            assert not np.array_equal(model.ranking(broken,cos),first['features'][:,:7])
            assert not np.array_equal(model.quota(model.ranking(broken,cos)[:,1]),
                                      model.quota(first['features'][:,1]))
            cfg['pilot'].append(dict(first=fingerprint(first['cost']),both=fingerprint(both['cost']),
                                   use=fingerprint(mask),changed=fingerprint(z['cost'])))
    cfg['observations'] = observations(data.SPEC,dict(archives=(0,len(cfg['archives'])),
        stories=(0,6144),both=(0,256),first=(0,128),damage=(0,4),work=(0,4),policy=(0,4)))
    print('Confirmed both panels, compacted reads, future isolation and damaged rankings.')


def fit(models,train):
    first,both = (read.run(models,k,train) for k in ('First','Both'))
    eq(first['read'][:,0],train['recent'])
    eq(first['reference'],both['reference'])
    eq(first['observed'][:,0],both['observed'][:,0])
    close(both['cost'],train['both'])
    target = (first['cost']-both['cost']).mean(1)
    hit = train['hit'][:,1]
    rules = model.fit(first['features'],target,hit)
    raw = dict(target=target,hit=hit,features=first['features'])
    for key in ('reference','observed','read'):
        raw[key] = both[key]
    for k,trace in [('First',first),('Both',both)]:
        raw[k+'_cost'],raw[k+'_w'] = trace['cost'],trace['w']
        raw[k+'_counts'] = trace['counts']
    info = dict(n=len(hit),second=int(hit.sum()),mean_gain=float(target.mean()),design={})
    for k,p in rules.items():
        raw.update({k+'_'+name:v for name,v in p.items()})
        d,n = len(p['raw_sd']),len(p['coeff'])
        info['design'][k] = dict(inputs=d,cross=n-d,coefficients=n+1,active=int((p['expanded_sd']>1.e-12).sum()))
    return raw,rules,info


def study(out,models,train,a,full,anchor,verify):
    raw,rules,info = fit(models,train)
    print('Fitted on',info['n'],'separate F478 rows.',flush=True)
    hashes = dict(training=save(out/'training.npz',raw,verify))
    random = model.random_half()
    eq(random,anchor['RandomHalf_take'])
    traces,result,errors = {},{},{}
    for k in model.MODES:
        z = traces[k] = read.run(models,k,a,rules,random)
        take = z['take']
        if k=='Both':
            consistent(z,full)
        if k in ('First','Both','Random','Half'):
            ref = 'RandomHalf' if k=='Random' else k
            eq(take,anchor[ref+'_take'])
            eq(z['counts'],anchor[ref+'_counts'])
            close(z['w'],anchor[ref+'_w'])
            close(z['cost'],anchor[ref+'_cost'])
        if k in model.RULES:
            score = model.evaluate(k,traces['First']['features'],rules)
            close(score,z['score'])
        if k not in ('First','Both'):
            consistent(subset(z,take),subset(traces['Both'],take))
            consistent(subset(z,~take),subset(traces['First'],~take))
        expected = np.where(take[:,None],anchor['Both_cost'],anchor['First_cost'])
        close(z['cost'],expected)
        errors[k] = float(np.max(np.abs(z['cost']-expected)))
        for key in ('counts','cost','score','w','take'):
            result[k+'_'+key] = z[key]
        print('Metered and verified',k,flush=True)
    result['features'] = traces['First']['features']
    hashes['evaluation'] = save(out/'evaluation.npz',result,verify)
    return dict(raw=hashes,training=info,deviation=errors,**compare(a,traces))


@torch.no_grad()
def main(mode,out,root):
    cfg,models,*panels = data.setup(root)
    gate = out/'setup.json'
    out.mkdir(parents=True,exist_ok=True)
    if mode=='preflight':
        qualify(cfg,models,*panels)
        assert cfg['frozen']==data.previous.frozen(models)
        write(gate,cfg)
        return
    approved=load(gate)
    assert all(approved[k]==v for k,v in cfg.items())
    assert all(t['value']==0 for t in approved['observations'])
    verify = mode=='verify'
    result = study(out,models,*panels,verify)
    result['setup'] = digest(gate)
    assert cfg['frozen']==data.previous.frozen(models)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print('F576',result['status'],'added',result['added'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
