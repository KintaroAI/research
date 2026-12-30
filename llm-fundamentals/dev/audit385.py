"""F385. Rebuild both address scores, all 256 tree shuffles and the conditional intervals."""
from pathlib import Path
import sys

import numpy as np

from subword_common import HERE,digest,load,fingerprint
from audit363 import projected
from audit382 import design

SPEC=HERE.parent/'tasks/00373-subword-fusion.json'
eq=np.testing.assert_array_equal
near=np.testing.assert_allclose
BASE=('Paired','TFIDF')
MIX=('Fusion','Switch')


def nouns(root,data,setup):
    f=root/'exp_00353/001_placement'
    assert digest(f/'verified.json')==setup['f353']
    panels=[np.load(root/p/'panel.npz') for p in ('exp_00330/001_referent','exp_00313/001_filtered')]
    x=np.vstack([p['ids'].reshape(-1,16) for p in panels])
    markers=np.concatenate([p['markers'].ravel() for p in panels])
    pos=np.concatenate([p['pos'].ravel() for p in panels])
    z=data['inputs']
    eq(x,z['original'])
    eq(pos,z['pos'])
    eq(markers,z['markers'])
    docs=set(np.concatenate([p['doc'].ravel() for p in panels]))
    assert len(docs)==1536
    assert docs.isdisjoint(r['doc'] for r in load(root/'exp_00358/001_actions/rows.json'))
    grid=data['data']
    letter=x[np.arange(1536),pos]
    hidden=x.copy()
    hidden[np.isin(x,markers)]=int(panels[0]['neutral'])
    assert (x!=hidden).sum()==1536+21
    eq(hidden,z['strict'])
    for w,token in enumerate(markers):
        rows=np.flatnonzero(letter==token)
        ordered=sorted(rows,key=lambda r:(pos[r],r))
        eq(ordered,z['order'][w])
        eq(hidden[ordered],grid['hidden'][:,w])
    ok=(grid['read']==grid['hidden']).all(2)
    labels=np.tile(np.arange(32)//4,2)
    assert ok.mean()>=.99 and min(ok[:,labels==a].mean() for a in range(8))>=.95
    projected(root,'Paired',dict(Message=grid['raw'].reshape(-1,512),Key=grid['key'].reshape(-1,128)))


def normalize(x):
    r=np.sqrt(np.sum(x*x,axis=-1,keepdims=True))
    return np.divide(x,r,out=np.zeros_like(x),where=r>0)


def routing(tree,u,dot,placements):
    """Recompute each child mean directly from the original leaves."""
    eq(np.sort(placements),np.broadcast_to(np.arange(16),placements.shape))
    eq(placements[0],np.arange(16))
    leaves=[[j] for j in range(16)]
    choices=[np.broadcast_to(placements[:,i],(32,len(placements))) for i in range(16)]
    alive=set(range(16))
    sim=u@u.T
    for i,j in tree:
        def relation(a,b):
            return sim[np.ix_(leaves[a],leaves[b])].mean()
        assert i<j and i in alive and j in alive
        assert relation(i,j)>=max(relation(a,b) for a in alive for b in alive if a<b)-1e-12
        left=dot[:,placements[:,leaves[i]]].mean(-1)
        right=dot[:,placements[:,leaves[j]]].mean(-1)
        choices.append(np.where(left>=right-1e-9,choices[i],choices[j]))
        alive.difference_update((i,j))
        alive.add(len(leaves))
        leaves.append(leaves[i]+leaves[j])
    assert sorted(leaves[-1])==list(range(16))
    return choices[-1]


def reconstruction(t,panel,z,perms,n):
    for e in range(12):
        contexts=t['ctx'][0,e%6,:,:n] if n<24 else np.tile(np.arange(24),(64,1))
        p=np.array([panel['key'][c,w].astype(float).mean(0) for w,c in enumerate(contexts)])
        bags=np.stack([np.bincount(panel['hidden'][c,w].ravel(),minlength=10000)
                       for w,c in enumerate(contexts)])
        s,q=t['support'][e,0],t['query'][e,0]
        tags=t['addresses'][e,0]
        weighted=bags*(1+np.log(17/(1+np.count_nonzero(bags[s],0))))
        def keys(x):
            y=x-x[s].mean(0)
            return normalize(y[s]),normalize(y[q])
        u,v=keys(p)
        a,b=keys(weighted)
        def proto(d,query,r):
            return query@normalize(np.stack([d[r==i].sum(0) for i in range(8)])).T
        dot=v@u.T
        near(dot,z['dot'][e],atol=1e-12)
        leaves=routing(z['tree'][e],u,dot,perms[e])
        eq(leaves,z['leaves'][e])
        eq(tags[leaves[:,0]],z['Tree-pred'][e])
        eq(tags[leaves[:,1:]],z['random'][e])
        first=proto(u,v,tags)
        second=proto(a,b,tags)
        scale=lambda x:normalize(x-x.mean(-1,keepdims=True))*np.sqrt(8)
        sdev=lambda i:np.sort(second[i])[-1]-np.sort(second[i])[-2]
        low=np.zeros(32,bool)
        low[sorted(range(32),key=sdev)[:11]]=True
        eq(low,z['low'][e])
        x=dict(Paired=first,TFIDF=second,Shuffled=proto(u,v,t['noise'][e,0]),
               Nearest=np.stack([dot[:,tags==j].max(1) for j in range(8)],1),
               Fusion=(scale(first)+scale(second))/2,Switch=np.where(low[:,None],first,second))
        for method,values in x.items():
            near(values,z[method][e],atol=1e-12,rtol=0)
            pred=[next(i for i,val in enumerate(row) if max(row)-val<=1e-9) for row in values]
            eq(pred,z[method+'-pred'][e])


def recount(report,t,z,samples,selected):
    labels=t['expected'][:,0]
    q=t['query'][:,0]
    hits={}
    random=z['random']==labels[:,:,None]
    for k,v in report['views'].items():
        h=random.mean(2) if k=='Random' else z[k+'-pred']==labels
        hits[k]=h
        assert v['rate']==h.mean()
        assert v['low']==h[z['low']].mean() and v['other']==h[~z['low']].mean()
        eq(v['bank'],[h[q//32==j].mean() for j in range(2)])
        eq(v['group'],[h[q%32//4==j].mean() for j in range(8)])
        sums=np.zeros(5000)
        for e in range(12):
            ordered=h[e][np.argsort(q[e])]
            sums+=ordered[selected[:,0,q[e,0]//32]].sum(1)
        eq(samples[k],sums/384)
    same=z['Paired-pred']==z['TFIDF-pred']
    assert report['agreement']==dict(n=same.sum(),correct=hits['Paired'][same].sum())
    for k in MIX:
        for b in BASE:
            r=hits[k].astype(int)-hits[b].astype(int)
            assert report['changes'][k][b]==dict(rescues=(r==1).sum(),damage=(r==-1).sum())
        eq(samples[k+'-lead'],samples[k]-np.maximum(samples['TFIDF'],samples['Paired']))
        gap=hits[k].mean()-max(hits[b].mean() for b in BASE)
        item=report[k]
        assert item['lead']==gap and item['bounds']==report['bounds'][k+'-lead']
        g=dict(overall=hits[k].mean()>=.25,directions=min(report['views'][k]['bank'])>=.2,lead=gap>=.03)
        expected='negative' if not all(g.values()) else 'success' if item['bounds'][0]>0 else 'inconclusive'
        assert item['checks']==g and item['decision']==expected
    rates=random.reshape(384,256).mean(0)
    eq(rates,samples['control_rates'])
    gain=hits['Tree'].mean()-rates.mean()
    high=np.percentile(rates,95)
    lead=hits['Tree'].mean()-hits['Nearest'].mean()
    assert report['connection']==dict(mean=rates.mean(),q95=high,lead=gain,versus_nearest=lead,
                                      placement=gain>=.03 and hits['Tree'].mean()>high)
    for b in ('Nearest','Random'):
        eq(samples['Tree-'+b],samples['Tree']-samples[b])
    for k,v in report['bounds'].items():
        near(v,np.percentile(samples[k],[2.5,97.5]),atol=1e-15)


def audit(out,root):
    setup=load(out/'setup.json')
    s=load(out/'scores.json')
    assert s==load(out/'verified.json') and s['setup']==digest(out/'setup.json')
    assert setup['spec_sha256']==digest(SPEC) and digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    for k,h in setup['code'].items():
        assert digest(HERE/(k+'.py'))==h
    data={}
    for k,h in s['raw'].items():
        path=out/(k+'.npz')
        assert digest(path)==h
        with np.load(path) as z:
            data[k]=dict(z)
        assert all(np.isfinite(x).all() for x in data[k].values())
    for k,hashes in dict(setup['sources'],data=setup['checks']).items():
        assert hashes=={field:fingerprint(x) for field,x in data[k].items()}
    f=root/'exp_00382/001_alias'
    assert digest(f/'verified.json')==setup['f382']
    t=data['schedule']
    with np.load(f/'schedule.npz') as earlier:
        for k,y in t.items():
            eq(y,earlier[k])
    design(t)
    draws=data['indices']
    eq(draws['selected'],np.load(f/'evidence.npz')['selected'])
    nouns(root,data,setup)
    for n in ('1','4','24'):
        z=data['choices-'+n]
        reconstruction(t,data['data'],z,draws['permutations'],int(n))
        recount(s['results'][n],t,z,data['draws-'+n],draws['selected'])
        print('Verified all mixtures and placements on',n,'contexts',flush=True)
    assert s['decision']==s['results']['4']['Fusion']['decision']
    print('F385 CPU recount passed')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
