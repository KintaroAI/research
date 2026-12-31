"""F569. Check against offline sorted pairs and direct mixture identities."""
import numpy as np
from recsa_echo_index import compile_cpp,recall,estimate
from recsa_echo_score import thresholds,verdict
from audit569 import independent,check,eq


def tests():
    lib=compile_cpp()
    rng=np.random.default_rng(569)
    for h in (5,64,512,16384):
        start=h+19
        for a in (1,2,20,500):
            x=rng.integers(a,size=start+2048,dtype='<u2')
            events=recall(lib,x,start,2048,h)
            eq(events,independent(x,start,2048,h))
            if a==1:
                eq(events[:,0],16)
                eq(events[:,4],min(16,h))
            y=x.copy()
            y[start+1024:]+=1
            now=recall(lib,y,start,2048,h)
            eq(now[:1024],events[:1024])
            eq(now[1024,[0,1,4,5,6,7]],events[1024,[0,1,4,5,6,7]])
            p=rng.uniform(0,16,size=len(events))
            for bad in (False,True):
                z,w,b=estimate(lib,p,events,bad)
                check(events,z,p,w,b,bad)
    x=np.tile(np.arange(11,dtype='<u2'),500)
    events=recall(lib,x,1200,4096,512)
    base=np.full(len(events),5.)
    loss,weight,_=estimate(lib,base,events)
    assert (base-loss).mean()>3 and weight[-1]>.49
    x=np.arange(8192,dtype='<u2')
    missing=recall(lib,x,3200,4096,512)
    eq(missing,0)
    eq(estimate(lib,base,missing)[0],base)
    for tag in ('Stories','Plays'):
        for t in thresholds(tag).values():
            c={k:[v]*3 for k,v in t.items()}
            assert verdict(c,t)=='success'
            for k,v in t.items():
                assert verdict(c|{k:[0]*3},t)=='negative'
                assert verdict(c|{k:[v,0,v]},t)=='inconclusive'
    print('F569 rolling index, horizon, prior bounds and positive controls passed')


if __name__=='__main__':
    tests()
