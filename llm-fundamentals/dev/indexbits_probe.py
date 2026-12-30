"""F414. Pack normalized index vectors, retaining the reader and stored text."""
import numpy as np
from payload_probe import interval

ARMS={'Full':16,'Four':4,'Two':2}


def bins(x,b):
    assert b in (2,4) and x.ndim==2 and x.shape[1]==128
    x=x.astype('f8')
    scale=np.linalg.norm(x,axis=1,keepdims=True)
    assert np.isfinite(scale).all() and scale.min()>0
    return np.floor((x/scale*np.sqrt(128)/6+.5)*(1<<b)).clip(0,(1<<b)-1).astype('u1')


def encode(x,b):
    assert x.dtype==np.dtype('<f2') and x.shape[1]==128
    if b==16:return np.ascontiguousarray(x).view('u1')
    ids=bins(x,b)
    data=(ids[:,:,None]>>np.arange(b-1,-1,-1))&1
    return np.packbits(data.reshape(len(x),-1),axis=1)


def decode(w,b):
    assert w.dtype==np.uint8 and w.shape[1]==16*b
    if b==16:return w.view('<f2')
    assert b in (2,4)
    ids=np.unpackbits(w,axis=1).reshape(len(w),128,b) @ (1<<np.arange(b-1,-1,-1))
    x=2.*ids+1-(1<<b)
    return (x/np.linalg.norm(x,axis=1,keepdims=True)).astype('<f2')


def verdict(size,coverage,keep,missing):
    tests=[(coverage,-.05),(keep,0),(missing,-.001)]
    if size<.70 or coverage['mean']<-.05 or keep['mean']<0 or missing['mean']<=-.001:
        return 'negative'
    return 'success' if all(x['ci'][0]>t for x,t in tests) else 'inconclusive'


def evaluate(a,totals):
    methods,tests,hits,present={},{},{},{}
    ix=a['present']
    for name in ARMS:
        ids=a[name+'IDs']
        gain=(a['suffix']-a[name+'Mix']).mean(1)
        present[name]=gain[ix]
        hits[name]=(ids[ix]==a['order'][ix,None]).any(1).astype('f8')
        winner=a[name+'Winner']
        accept=a[name+'Accept']
        s=methods[name]=dict(covered=int(hits[name].sum()),correct=int((winner[ix]==a['order'][ix]).sum()),
                             admitted=int(accept.sum()),changes=int((winner!=a['FullWinner']).sum()),
                             gates=int((accept!=a['FullAccept']).sum()),present=interval(present[name]),
                             missing=interval(gain[a['missing']]))
        if name=='Full':continue
        size=1-totals[name]['index']/totals['Full']['index']
        cov=interval(hits[name]-hits['Full'])
        keep=interval(present[name]-.8*present['Full'])
        tests[name]=dict(reduction=size,coverage=cov,margin=keep,
                         decision=verdict(size,cov,keep,s['missing']))
    return dict(methods=methods,storage=totals,tests=tests,decision=tests['Four']['decision'])
