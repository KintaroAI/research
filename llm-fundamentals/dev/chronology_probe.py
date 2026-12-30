"""F369. Separate the cost of crossing a boundary from predicting inside a piece."""
import numpy as np
import ordering_probe as order

PATHS=order.PATHS.astype(int)
# For order ABCD use the first and second pieces of ABCD followed by the
# second piece of BC** and the second piece of CD**. Suffixes are invisible.
PAIR=np.array([[np.flatnonzero((PATHS[:,:2]==p[i:i+2]).all(1))[0]
                for i in (1,2)] for p in PATHS])


def prices(cost):
    assert cost.ndim==3 and cost.shape[1:]==(24,64)
    assert np.isfinite(cost).all() and (cost>=0).all()
    x=cost.astype('f8').reshape(-1,24,4,16)
    for j in range(0,24,2):
        np.testing.assert_array_equal(x[:,j,:2],x[:,j+1,:2])
    for j in range(0,24,6):
        for k in range(j+1,j+6):np.testing.assert_array_equal(x[:,j,0],x[:,k,0])
    pair=np.concatenate([x[:,:,:2],x[:,PAIR,1]],2)
    return dict(Full=x.sum((2,3)),Inside=x[:,:,:,4:].sum((2,3)),
                Boundary=x[:,:,:,:4].sum((2,3)),Pairs=pair.sum((2,3)),
                PairsInside=pair[:,:,:,4:].sum((2,3)))


def pick(z,perm):
    i=z.argmin(1)
    path=PATHS[i]
    tie=(z==z.min(1,keepdims=True)).sum(1)>1
    m=order.mark(path,tie,perm)
    return dict(rates={j:float(x.mean()) for j,x in m.items()},
                count=int(m['exact'].sum())),m['exact'],path


def decision(control,rate,edges,change,lower):
    if control<.45:return 'inconclusive'
    if rate<.1 or edges<.3 or change<.03-1e-12:return 'negative'
    return 'success' if lower>0 else 'inconclusive'


def analyze(cost,perm,split):
    methods,paths,hits={},{},{}
    for k,p in prices(cost).items():
        methods[k],hits[k],paths[k]=pick(p,perm)
    diff=hits['Full'].astype('f8')
    return dict(methods=methods,full=order.interval(diff),
                gains={k:order.interval(diff-v) for k,v in
                       dict(Split=split,Inside=hits['Inside'],Pairs=hits['Pairs']).items()}),paths


def result(control,z):
    a,b=z['methods']['Full']['rates'],z['gains']['Split']
    return decision(control,a['exact'],a['edges'],b['mean'],b['ci95'][0])


def controls():
    order.controls()
    # In each synthetic example score a left-to-right chain of four symbols.
    rank=np.argsort(PATHS,axis=1)
    chain=rank[:,PATHS]
    x=np.zeros((24,24,4,16))
    x[:,:,1:]=(np.diff(chain,axis=2)!=1)[:,:,:,None]
    scores=prices(x.reshape(24,24,64))
    for score in scores.values():
        assert pick(score,rank)[1].all()
        test,success,_=pick(score*0,rank)
        assert success.sum()==1 and test['rates']['tied']==1
    np.testing.assert_array_equal(scores['Full'],scores['Boundary']+scores['Inside'])
    args=[.45,.1,.3,.03,.001]
    assert decision(*args)=='success'
    for i in range(len(args)):
        z=args.copy()
        z[i]-=.001
        assert decision(*z)==('inconclusive' if i in (0,4) else 'negative')
    assert decision(.4,0,0,-.01,0)=='inconclusive'
