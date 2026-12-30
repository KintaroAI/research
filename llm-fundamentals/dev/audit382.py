"""F382. Reconstruct support, address, paired lookup and word-level sampling on CPU."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import torch
from audit363 import projected
from subword_common import HERE,digest,load,fingerprint

SPEC=HERE.parent/'tasks/00370-subword-alias.json'
BASE=('Copy','Unpaired','TFIDF','Table')
eq=np.testing.assert_array_equal
close=np.testing.assert_allclose


def contexts(root,setup,arrays):
    p=root/'exp_00358/001_actions'
    assert digest(p/'verified.json')==setup['f358']
    assert digest(p/'panel.npz')==load(p/'source.json')['panel']
    panel=np.load(p/'panel.npz')
    readings={o['group']:o['value'] for o in setup['observations']}
    for i,title in enumerate(('Verbs','Adjectives')):
        d=arrays[title]
        eq(panel['ids'][i],d['visible_ids'])
        neutral=panel['ids'][i].copy()
        chosen=np.isin(neutral,panel['markers'][i])
        assert chosen.sum()==1536+i
        neutral[chosen]=panel['neutral'][i]
        eq(neutral,d['masked'])
        assert all(fingerprint(x)==setup['checks'][i][name] for name,x in d.items())
        for arm in ('Paired','Copy','Unpaired'):
            raw=d['Paired-message' if arm=='Paired' else arm+'-raw'].reshape(1536,-1)
            keys=d[arm+'-key'].reshape(1536,-1)
            projected(root,arm,dict(Message=raw,Key=keys))
            path=p/(title+'-'+arm+'.npz')
            assert digest(path)==load(p/'verified.json')['raw'][title+'-'+arm]
            with np.load(path) as z:
                if arm=='Paired':
                    eq(z['key'][:1536],d['visible'].reshape(1536,-1))
                match=np.ones(1536,bool)
                if i:
                    match[499]=False
                eq(z['key'][-1536:][match],keys[match])
                eq(z['raw'][-1536:][match],raw[match])
            ok=(neutral==d[arm+'-read']).all(2)
            group=np.tile(np.arange(32)//4,2)
            floor=min(ok[:,group==j].mean() for j in range(8))
            assert floor==readings[title+'-'+arm+'-worst']>=.95
            assert ok.mean()==readings[title+'-'+arm]>=.99
        weights=root/'exp_00332/001_align/Paired.pt'
        table=torch.load(weights,map_location='cpu',weights_only=True)['tree.base.table.weight'].numpy()
        for j,x in enumerate(neutral):
            eq(table[x].astype(float).mean(1),d['table'][j])


def design(t):
    for a in range(2):
        for w in range(64):
            context=t['ctx'][a,:,w]
            eq(np.sort(context.ravel()),np.arange(24))
            assert ((context<12).sum(1)==2).all()
            assert (context[:,0]<12).sum()==3
        for bank in range(2):
            examples=[set() for _ in range(8)]
            for e in range(6*bank,6*bank+6):
                support=t['support'][e,a]
                test=t['query'][e,a]
                eq(np.sort(test),np.arange(32)+(1-bank)*32)
                assert set(test).isdisjoint(support)
                eq(np.bincount(t['noise'][e,a]),np.full(8,2))
                for j in range(8):
                    label=t['route'][e,a,j]
                    chosen=support[t['addresses'][e,a]==label]
                    assert len(chosen)==2 and (chosen//4==bank*8+j).all()
                    examples[j].add(tuple(sorted(chosen%4)))
                    eq(np.sort(test[t['expected'][e,a]==label]),(1-bank)*32+4*j+np.arange(4))
            assert all(group==set(combinations(range(4),2)) for group in examples)
    for old,new in t['table']:
        assert set(old.ravel())==set(new.ravel())==set(range(64)) and (old!=new).all()


def unit(x):
    return x/np.sqrt((x*x).sum(1,keepdims=True))


def scores(t,d,e,a,n):
    # Reconstruct each profile and compose the address from its two demonstrations.
    support=t['support'][e,a]
    query=t['query'][e,a]
    tags=t['addresses'][e,a]
    chosen=t['ctx'][a,e%6,:,:n] if n<24 else np.tile(np.arange(n),(64,1))
    ids=d['masked'][chosen,np.arange(64)[:,None]]
    bags=np.stack([np.bincount(sequence.ravel(),minlength=10000) for sequence in ids])
    df=np.count_nonzero(bags[support],axis=0)
    features={'TFIDF':bags*(1+np.log(17/(1+df)))}
    sources=dict(Copy='Copy-key',Paired='Paired-key',Unpaired='Unpaired-key',
                 Raw='Paired-message',Table='table',Visible='visible')
    for name,field in sources.items():
        features[name]=np.stack([d[field][c,w].astype(float).mean(0) for w,c in enumerate(chosen)])
    features['Shuffled']=features['Paired']
    result={}
    for name,values in features.items():
        center=values[support].mean(0)
        z=unit(values-center)
        index=t['noise'][e,a] if name=='Shuffled' else tags
        groups=[support[index==j] for j in range(8)]
        centers=np.stack([z[g].sum(0) for g in groups])
        result[name]=z[query]@unit(centers).T
        if name=='Paired':
            result['Nearest']=np.stack([(z[query]@z[g].T).max(1) for g in groups],1)
    return result


def views(data,n,metrics):
    t=data['schedule']
    trace=data['lookup-'+str(n)]
    preds,truth,ties={},{},{}
    expected=t['expected']
    for k in metrics:
        preds[k]=np.empty((12,2,32),int)
        ties[k]=np.empty((12,2,32),bool)
    for e,a in np.ndindex(12,2):
        x=data[('Verbs','Adjectives')[a]]
        arrays=scores(t,x,e,a,n)
        assert set(metrics)==set(arrays)
        for k,v in arrays.items():
            close(trace[k+'-sim'][e,a],v,rtol=0,atol=1e-12)
            for j,row in enumerate(v):
                best=np.flatnonzero(max(row)-row<=1e-9)
                preds[k][e,a,j]=best[0]
                ties[k][e,a,j]=len(best)>1
        sim=trace['TFIDF-sim'][e,a]
        gap=lambda j:np.sort(sim[j])[-1]-np.sort(sim[j])[-2]
        eq(np.sort(sorted(range(32),key=gap)[:11]),np.flatnonzero(trace['low'][e,a]))
    for k,p in preds.items():
        eq(trace[k+'-pred'],p)
        hit=p==expected
        eq(trace[k+'-hit'],hit)
        for e,table in enumerate(t['table']):
            for i,grid in enumerate(table):
                need=grid[np.ix_(*expected[e])]
                got=grid[np.ix_(*p[e])]
                eq(need,trace['goal'][e,i])
                eq(got,trace[k+'-values'][e,i])
                eq(got==need,np.outer(hit[e,0],hit[e,1]))
        for group,mask in (('all',np.ones_like(hit)),('ambiguous',trace['low'])):
            subset=hit[mask].reshape(12,2,-1)
            means=subset.mean(2)
            size=subset.shape[-1]
            correct=sum(int(v.sum())*int(w.sum()) for v,w in subset)
            target=metrics[k][group]
            eq(means,target['episodes'])
            eq(target['axis'],means.mean(0))
            close(target['joint'],correct/(size*size*12),atol=1e-15)
            assert target['product']==np.prod(means.mean(0)) and target['n']==12*size
            eq(ties[k][mask].reshape(12,2,-1).sum((0,2)),target['ties'])


def resampling(t,z,draws,stats,reported):
    selected=draws['selected']
    null=draws['permute']
    group=np.arange(32)//4
    assert selected.shape==null.shape==(5000,2,2,32)
    assert (selected//4==group).all() and (np.sort(null)==group).all()
    hits={}
    random=np.zeros((5000,2),int)
    for arm in ('Paired',*BASE):
        fractions=np.zeros((5000,12,2))
        for e,a in np.ndindex(12,2):
            words=t['query'][e,a]
            bank=int(words[0]//32)
            row=np.argsort(words)
            positions=selected[:,a,bank]
            good=z[arm+'-hit'][e,a,row]
            fractions[:,e,a]=good[positions].mean(-1)
            if arm=='Paired':
                shuffled=t['route'][e,a,null[:,a,bank]]
                random[:,a]+=(shuffled==z['Paired-pred'][e,a,row]).sum(-1)
        values=(fractions[:,:,0]*fractions[:,:,1]).mean(1)
        eq(stats[arm],values)
        hits[arm]=values
        if arm=='Paired':
            eq(stats['axes'],fractions.mean(1))
    eq(stats['gap'],hits['Paired']-np.stack([hits[k] for k in BASE]).max(0))
    eq(stats['null'],random)
    observed=z['Paired-hit'].sum((0,2))
    eq(reported['observed'],observed)
    eq(reported['p'],(1+(random>=observed).sum(0))/5001)
    for target,field in (('axis','axes'),('joint','Paired'),('gap_bounds','gap')):
        close(reported[target],np.percentile(stats[field],[2.5,97.5],axis=0),atol=1e-15)


def audit(out,root):
    torch.set_num_threads(3)
    s=load(out/'scores.json')
    setup=load(out/'setup.json')
    assert s==load(out/'verified.json') and s['setup']==digest(out/'setup.json')
    assert digest(SPEC)==setup['spec_sha256'] and digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    for k,h in setup['code'].items():
        assert digest(HERE/(k+'.py'))==h
    data={}
    for name,h in s['raw'].items():
        path=out/(name+'.npz')
        assert digest(path)==h
        with np.load(path) as z:
            data[name]=dict(z)
        assert all(np.isfinite(x).all() for x in data[name].values())
    for k in ('schedule','evidence'):
        assert setup[k]=={field:fingerprint(x) for field,x in data[k].items()}
    contexts(root,setup,data)
    design(data['schedule'])
    for size in (1,4,24):
        views(data,size,s['views'][str(size)])
        print('Checked both tables and all scores at',size,flush=True)
    stats=s['sensitivity']
    resampling(data['schedule'],data['lookup-4'],data['evidence'],data['sensitivity'],stats)
    v=s['views']['4']
    rates=v['Paired']['all']
    assert stats['gap']==rates['joint']-max(v[k]['all']['joint'] for k in BASE)
    gates=dict(axis=min(rates['axis'])>=.25,joint=rates['joint']>=.0625,gap=stats['gap']>=.01)
    checks=dict(permutations=max(stats['p'])<=.01,lower=stats['gap_bounds'][0]>0)
    outcome='negative' if not all(gates.values()) else 'success' if all(checks.values()) else 'inconclusive'
    assert s['result']==dict(decision=outcome,point=gates,checks=checks) and s['decision']==outcome
    print('Independent word-level resampling and decision passed.')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
