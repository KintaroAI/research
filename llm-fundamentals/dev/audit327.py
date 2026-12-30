"""Recheck source, schedule, directional target order and scores from saved arrays on CPU."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

DEV=Path(__file__).resolve().parent
SPEC=DEV.parent/'tasks/00315-subword-sibling.json'


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def fp(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def interval(data,reference,kind='gallery'):
    per=data.reshape(len(data),-1).mean(1)
    if kind=='gallery':
        assert len(per)==48
        gen=np.random.default_rng(3101)
        indices=np.concatenate((2*gen.integers(24,size=(5000,24)),2*gen.integers(24,size=(5000,24))+1),1)
        np.testing.assert_allclose(reference['episodes'],per,rtol=0,atol=1e-12)
    else:
        indices=np.random.default_rng(3274).integers(len(per),size=(5000,len(per)),dtype='i4')
    limits=np.percentile(per[indices].mean(1),[2.5,97.5])
    np.testing.assert_allclose(reference['ci95'],limits,rtol=0,atol=1e-12)
    assert abs(per.mean()-reference['estimate'])<1e-12
    return limits[0]


def win(x):
    contenders=x.max(-1,keepdims=True)-x<=1e-9
    right=contenders[...,np.arange(8),np.arange(8)]
    return right/contenders.sum(-1)


def gallery(z,name,expected,words,pos):
    x=z[name].astype(np.float64).reshape(9,48,2,8,-1)
    x-=z[name+'valid'].mean(axis=0,dtype=np.float64)
    x/=np.sqrt((x*x).sum(-1,keepdims=True))
    base=x[0]
    scores=[]
    for i in range(9):
        scores.append(np.einsum('nbik,nbjk->nbij',x[i] if i==1 else base,x[i,:,::-1]))
    a,b=win(scores[0]),win(scores[1])
    displaced=np.stack([win(np.roll(scores[r+1],-r,axis=3)) for r in range(1,8)]).mean(0)
    offset=[scores[0],*scores[2:]]
    fixed=np.mean([win(np.stack([offset[(i-k)%8][...,i] for k in range(8)],-1)) for i in range(8)],0)
    correct=words==z['open16'].reshape(words.shape)
    exact=correct.all(-1)
    joint=a*exact[:,::-1]
    marker=np.take_along_axis(correct,pos[...,None],axis=-1)[...,0]
    for label,data in [('intact',a),('neutral',b),('joint',joint),('rotated',displaced),('fixed',fixed),
                       ('exact',exact),('token',correct),('marker',marker),('marker_return',a*marker[:,::-1])]:
        interval(data,expected[label])
    np.testing.assert_allclose(a.mean((0,1)),expected['families'])
    np.testing.assert_allclose(a.mean((0,2)),expected['directions'])
    n=np.unique(z[name][:768],axis=0,return_counts=True)[1]
    assert expected['unique']==len(n) and expected['largest']==max(n)/768
    return dict(intact=a,neutral=b,joint=joint,spread=max(n)/768)


def sources(out,f257,f313,f314,result):
    meta=load(out/'setup.json')
    assert meta['spec_sha256']==sha(SPEC) and load(SPEC)['plan_sha256']==sha(SPEC.with_suffix('.md'))
    assert result['setup']==sha(out/'setup.json')
    for k,h in meta['code'].items():assert h==sha(DEV/(k+'.py'))
    for gate,record in zip(sum((load(SPEC)[g] for g in ('input','control','measurement')),[]),
                           meta['observations'],strict=True):
        assert record['value']==gate['limit']==0 and record['group']==gate['group']
        assert record['count']>=gate['min_count']
    for n,path in ((257,f257),(313,f313),(314,f314)):
        assert sha(path/'verified.json')==meta['f'+str(n)]
    train=np.memmap(f257/'train.bin',mode='r',dtype='<u2')
    assert sha(f257/'train.bin')==load(f257/'verified.json')['splits']['train']['sha']
    starts=np.random.default_rng(3272).integers(0,len(train)-63,size=262144)
    assert fp(starts)==meta['start']
    x=train[starts[:,None]+np.arange(64)]
    rng=np.random.default_rng(3273)
    pos=np.argsort(rng.random(x.shape,dtype=np.float32),axis=-1)[:,:8]
    y=x.copy()
    y[np.arange(len(x))[:,None],pos]=rng.integers(0,10000,size=(len(x),8),dtype='<u2')
    assert fp(np.stack([x,y],1))==meta['training']
    assert sha(f313/'panel.npz')==load(f313/'verified.json')['raw']
    assert sha(f314/'Eight.pt')==load(f314/'verified.json')['updates']['Eight']['weights']
    with np.load(f313/'panel.npz') as panel:
        words=panel['ids']
        assert words.shape==(48,2,8,16)
        return words,panel['pos']


def main(out,f257,f313,f314):
    result=load(out/'verified.json')
    assert result==load(out/'scores.json')
    words,pos=sources(out,f257,f313,f314,result)
    test=np.memmap(f257/'report.bin',dtype='<u2',mode='r')[np.arange(2048)[:,None]*768+np.arange(64)]
    views={}
    for name in ['Start','Shift','Copy','Sibling']:
        if name!='Start':
            log=result['training'][name]
            assert log['weights']==sha(out/(name+'.pt')) and log['log']==sha(out/(name+'-steps.npy'))
            stats=np.load(out/(name+'-steps.npy'))
            assert stats.shape==(log['steps'],9) and np.isfinite(stats).all()
            np.testing.assert_allclose(stats[:,0],stats[:,2]+(name!='Copy')*stats[:,3],atol=1e-5)
            np.testing.assert_allclose(stats[:,2],stats[:,4:8].mean(1)+.5*stats[:,8],atol=1e-5)
            assert log['steps']==8192 or (log['steps']==4096 and
                        max(log['checks'][str(i)]['token'] for i in [2048,4096])<.90)
        path=out/(name+'.npz')
        assert sha(path)==result['raw'][name]
        s=result['scores'][name]
        with np.load(path) as z:
            np.testing.assert_array_equal(test,z['ids'])
            np.testing.assert_array_equal(z['donor'],np.roll(z['new'],1024,axis=0))
            if name=='Start':
                with np.load(f314/'Eight.npz') as archive:
                    assert np.mean(archive['pred'][3,0]==z['old'])>.99
            for k in ('old','donor','new'):
                ok=test==z[k]
                interval(ok,s[k]['token'],'test')
                interval(ok.all(1),s[k]['exact'],'test')
            exact=ok.all(-1).astype(float)
            p,t=(z[k].astype('f8').reshape(256,8,4,512) for k in ('pred','other'))
            similarity=np.einsum('ngpd,nhpd->npgh',p,t[:,:,[1,0,3,2]])
            hit=win(similarity)
            interval(hit,s['forecast'],'test')
            gallery(z,'raw',s['raw'],words,pos)
            views[name]=dict(**gallery(z,'key',s['key'],words,pos),exact=exact,forecast=hit)
        print(name,'category, exact return, exact root, adjacent',
              *(views[name][key].mean() for key in ['intact','joint','exact','forecast']))
    main=views['Sibling']
    paired=result['paired']
    lows=[interval(main['intact']-main['neutral'],paired['neutral'])]
    for k in ('Copy','Shift'):
        for metric in ('intact','joint'):
            lows.append(interval(main[metric]-views[k][metric],paired[k+metric]))
    change=main['exact']-views['Copy']['exact']
    interval(change,paired['text'],'test')
    forecast=interval(main['forecast']-views['Shift']['forecast'],paired['forecast'],'test')
    q=main['intact']
    outc=dict(category=q.mean()>=.25,joint=main['joint'].mean()>=.2,directions=q.mean((0,2)).min()>.125,
              general=(q.mean((0,1))>.125).sum()>=6,spread=main['spread']<=.05,
              paired=min(lows)>0,exact=main['exact'].mean()>=.85,within_five=change.mean()>=-.05-1e-12,
              predictive=forecast>0)
    assert outc==result['verdicts']
    passed=all(v for k,v in outc.items() if k!='predictive') and not result.get('stopped',False)
    assert (result['decision']=='success')==passed
    print('F327 CPU audit passed',result['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
