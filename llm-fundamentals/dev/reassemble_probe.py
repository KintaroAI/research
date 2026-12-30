"""F390. Enumerate eight-fragment paths, composing unlabelled pairs at query time."""
from itertools import permutations
import numpy as np
from ordering_probe import interval

PAIRS=np.array(list(permutations(range(8),2)))
QUADS=np.array(list(permutations(range(8),4)))
PATHS=np.array(list(permutations(range(8))),dtype='u1')
NAMES=('Child','Low','High','Together','Aligned','Displaced')
PAIR_ID=np.full((8,8),-1)
PAIR_ID[tuple(PAIRS.T)]=np.arange(len(PAIRS))
QUAD_ID=np.full((8,)*4,-1)
QUAD_ID[tuple(QUADS.T)]=np.arange(len(QUADS))
BEFORE=PAIR_ID[tuple(QUADS[:,:2].T)]
AFTER=PAIR_ID[tuple(QUADS[:,2:].T)]
LINKS=PAIR_ID[PATHS[:,:-1],PATHS[:,1:]]
CONTEXT=QUAD_ID[tuple(PATHS[:,j:j+5] for j in range(4))]


def panel(windows,rank,gap):
    start=80 if gap==0 else 24
    offsets=start+(16+gap)*rank.astype(int)
    return windows[np.arange(len(rank))[:,None,None],offsets[:,:,None]+np.arange(16)]


def integer(x):
    assert np.isfinite(x).all() and np.abs(x).max()<2.01
    return np.rint(x*1e6).astype('i4')


def solve(child,low,high):
    assert child.shape==low.shape==(len(high),56) and high.shape[1]==1680
    assert max(np.abs(x).max() for x in (child,low,high))<=2010000
    out=np.empty((len(high),len(NAMES),9),'u1')
    for i in range(0,len(high),32):
        end=min(i+32,len(high))
        sl=slice(i,end)
        def collect(table,cols):
            total=np.zeros((end-i,len(PATHS)),dtype='i4')
            for col in cols.T:total+=table[sl][:,col]
            return total
        def put(k,total):
            best=total.argmax(1)
            row=out[sl,NAMES.index(k)]
            row[:,:8]=PATHS[best]
            row[:,8]=(total==total.max(1,keepdims=True)).sum(1)>1
        put('Child',collect(child,LINKS))
        full=collect(low,LINKS)
        put('Low',full)
        upper=collect(high,CONTEXT)
        put('High',upper)
        base=full+collect(low,LINKS[:,::6])
        put('Together',base+upper)
        put('Aligned',full+collect(low,LINKS[:,::2])+collect(high,CONTEXT[:,::2]))
        wrong=high[np.arange(i-1,end-1)]
        total=base.copy()
        for col in CONTEXT.T:total+=wrong[:,col]
        put('Displaced',total)
    return out


def rule(rate,gain,control,other,lo,ctrl,bound):
    if min(rate-.05,gain-.02,other+.03)<-1e-12 or control<=0:return 'negative'
    if min(lo,ctrl,bound+.03)<=0:return 'inconclusive'
    return 'success'


def summary(a):
    rank=a['rank']
    methods,hits={},{}
    i,j=np.triu_indices(8,1)
    for name,z in zip(NAMES,a['choices'].transpose(1,0,2),strict=True):
        seq=np.take_along_axis(rank,z[:,:8],axis=1).astype(int)
        good=np.diff(seq,axis=1)==1
        hits[name]=good.all(1)
        methods[name]=dict(exact=int(hits[name].sum()),links=int(good.sum()),
                           precedence=int((seq[:,i]<seq[:,j]).sum()),ties=int(z[:,8].sum()))
    for name,row in methods.items():
        row.update(rescues=int((hits[name]&~hits['Low']).sum()),losses=int((hits['Low']&~hits[name]).sum()))
    d={k:interval(hits['Together'].astype('f8')-hits[k]) for k in ('Low','Displaced','Child')}
    decision=rule(hits['Together'].mean(),*(v['mean'] for v in d.values()),
                  *(v['ci95'][0] for v in d.values()))
    return dict(n=len(rank),methods=methods,differences=d,decision=decision)


def controls():
    for catalog,shape in [(PAIRS,(56,2)),(QUADS,(1680,4)),(PATHS,(40320,8))]:
        assert catalog.shape==shape and np.unique(catalog,axis=0).shape==shape
        assert (np.diff(np.sort(catalog.astype(int),axis=1),axis=1)>0).all()
    assert (LINKS>=0).all() and (CONTEXT>=0).all()
    args=[.05,.02,.01,-.03,.01,.01,-.029]
    assert rule(*args)=='success'
    for i in range(7):
        z=args.copy()
        z[i]-=.02
        assert rule(*z)==('negative' if i<4 else 'inconclusive')
