"""F359. Score possible directed paths without source positions."""
from functools import lru_cache
from itertools import permutations
import numpy as np

PATHS=np.array(list(permutations(range(4))),dtype='u1')
SHIFTS={'Contiguous':[32,48,64,80],'Gap':[32,64,96,128]}
CONTROLS=('Coin','Displaced','Average','Cosine')


def sentences(windows,pieces):
    ends=np.array([p.endswith((b'.',b'!',b'?')) for p in pieces])
    starts=np.array([len(p)>1 and p[0]==32 and 65<=p[1]<=90 for p in pieces])
    found=ends[windows[:,:-1]]&starts[windows[:,1:]]
    result=[]
    for i,mask in enumerate(found):
        br=np.flatnonzero(mask)+1
        chosen=br[:-1][np.diff(br)>=16]
        if len(chosen)>=4:result.append([i,*chosen[:4]])
    return np.asarray(result,dtype=int).reshape(-1,5)


def panels(windows,pieces):
    rng=np.random.default_rng(3591)
    ix=np.arange(len(windows))
    starts={k:(ix,np.tile(v,(len(ix),1))) for k,v in SHIFTS.items()}
    selected=sentences(windows,pieces)
    if len(selected)>=256:starts['Sentence']=selected[:,0],selected[:,1:]
    for name,(rows,pos) in starts.items():
        # At slot k is a fragment with original chronological rank perm[k].
        perm=rng.permuted(np.tile(np.arange(4,dtype='u1'),(len(rows),1)),axis=1)
        t=np.take_along_axis(pos,perm,axis=1)
        text=windows[rows[:,None,None],t[:,:,None]+np.arange(16)]
        yield name,dict(rows=rows,pos=pos,perm=perm,ids=text)


def edges(f,b,y):
    def sim(x):
        return np.einsum('nid,njd->nij',x,y,dtype=np.float64)
    front,past=sim(f),sim(b)
    v=front-past
    return dict(Full=front+past.transpose(0,2,1),Delta=v-v.transpose(0,2,1))


def solve(scores):
    total=np.sort(scores[:,PATHS[:,:3],PATHS[:,1:]],axis=2).sum(2)
    ties=total.max(1,keepdims=True)==total
    return PATHS[total.argmax(1)],ties.sum(1)>1


def mark(path,tie,perm):
    chain=np.take_along_axis(perm.astype(int),path,axis=1)
    d=np.diff(chain,axis=1)
    a,b=np.triu_indices(4,1)
    return dict(exact=(d==1).all(1),either=((d==1).all(1)|(d==-1).all(1)),
                edges=(d==1).mean(1),precedence=(chain[:,a]<chain[:,b]).mean(1),
                first=chain[:,0]==0,last=chain[:,-1]==3,tied=tie)


def score(x,perm):
    metrics=mark(*solve(x),perm)
    return dict(rates={k:float(v.mean()) for k,v in metrics.items()},
                count=int(metrics['exact'].sum())),metrics['exact']


def interval(x):
    rng=np.random.default_rng(3592)
    draws=np.concatenate([x[rng.integers(len(x),size=(100,len(x)),dtype='i4')].mean(1)
                          for i in range(50)])
    return dict(mean=float(x.mean()),ci95=np.quantile(draws,[.025,.975]).tolist())


def decision(exact,edges,read,gap,low):
    if exact<.20 or edges<.40 or read<.95 or gap<=0:return 'negative'
    return 'success' if low>0 else 'inconclusive'


def judge(read,matrices,perm):
    views,correct={},{}
    for k,x in matrices.items():views[k],correct[k]=score(x,perm)
    a=views['Ordered']['rates']
    wins=correct['Ordered'].astype('f8')
    contrast={k:interval(wins-correct[k]) for k in CONTROLS}
    verdict=decision(a['exact'],a['edges'],read,min(v['mean'] for v in contrast.values()),
                     min(v['ci95'][0] for v in contrast.values()))
    return dict(views=views,ordered=interval(wins),contrast=contrast,decision=verdict)


def controls():
    v=np.tile(np.eye(4)[None,:,:],(24,1,1))
    ix=np.arange(24)[:,None]
    y=v[ix,PATHS]
    f,b=np.roll(v,-1,axis=1),np.roll(v,1,axis=1)
    f[:,3]=b[:,0]=0
    a=edges(f[ix,PATHS],b[ix,PATHS],y)
    for q in a.values():
        s,w=score(q,PATHS)
        assert s['count']==24 and w.all() and not s['rates']['tied']
        u,w=score(q.transpose(0,2,1),PATHS)
        assert u['rates']['either']==1 and not w.any()
        tied,w=score(q*0,PATHS)
        assert tied['rates']['tied']==1 and w.sum()==1
        assert tied['rates']['precedence']==.5 and tied['rates']['edges']==.25
    assert score(edges(np.roll(f[ix,PATHS],5,axis=0),np.roll(b[ix,PATHS],5,axis=0),y)['Full'],PATHS)[0]['count']<24
    for i in range(5):
        args=[.2,.4,.95,.01,.01]
        assert decision(*args)=='success'
        args[i]-=.01
        assert decision(*args)==('inconclusive' if i==4 else 'negative')
    x=np.zeros((1,224),dtype=int)
    x[:,::17]=1
    x[:,1::17]=2
    np.testing.assert_array_equal(sentences(x,[b' ok',b'.',b' He']),[[0,1,18,35,52]])
