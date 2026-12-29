"""F207. Regenerate each read from raw aligned intervals, without rolling stacks."""
from functools import lru_cache

import numpy as np
from attention_idle_study import heads, reference
from attention_idle_verify import static


def slow(x,kind,first,size):
    x=x.astype(np.float64,copy=False)
    n=len(x)
    if kind=='Random':
        ids=np.random.default_rng([207,first,size]).permutation(n)
    elif kind in ('Key','Value'):
        def split(a,depth):
            if not depth:
                return [a]
            y=x[a,int(kind=='Value')]
            axis=int(np.argmax(y.max(axis=0)-y.min(axis=0)))
            order=np.lexsort((np.arange(len(a)),y[:,axis]))
            u,v=np.split(a[order],2)
            return split(u,depth-1)+split(v,depth-1)
        ids=np.concatenate(split(np.arange(n),4))
    else:
        ids=np.arange(n)
    assert np.array_equal(np.sort(ids),np.arange(n))
    return np.stack([x[part].sum(axis=0)/len(part) for part in np.split(ids,16)])


def rebuild(z,records):
    @lru_cache(None)
    def node(start,size,kind):
        if kind=='Time' or size==1:
            raw=z[128*start:128*(start+size),1:]
        else:
            half=size//2
            raw=np.vstack([node(start,half,kind),node(start+half,half,kind)])
        return slow(raw,kind,start,size)
    worst=0.
    for arm,service,kind in [('Now',-1,'Key'),('Time',0,'Time'),('Key',8,'Key'),
                             ('Value',8,'Value'),('Slow',6,'Key'),('Random',8,'Random')]:
        slots=0
        for t in range(1,66):
            end=min(t,64)
            done=0
            for burst in range(8,end,8):
                done=min(burst-2,done+service)
            old=max(0,end-2)
            if service<0 or (service and t==65):
                done=old
            if not service:
                done=0
            blocks=[]
            weights=[]
            start=0
            visible=0
            for e in reversed(range(old.bit_length())):
                size=1<<e
                if size&old:
                    grouping=kind if start+size<=done else 'Time'
                    if grouping!='Time':
                        visible+=size
                    blocks.append(node(start,size,grouping))
                    weights.extend([size*8]*16)
                    start+=size
            assert start==old
            tail=z[128*old:128*end,1:].astype(np.float64)
            weights.extend([1]*len(tail))
            assert sum(weights)==end*128
            blocks.append(tail)
            slots+=len(weights)
            expected=static(np.vstack(blocks),z[128*end-1,0].astype(np.float64),np.array(weights))
            actual=records[arm+'_out'][t-1] if t<65 else records[arm+'_final']
            worst=max(worst,float(abs(expected-actual).max()))
            a,b,c,p,d,r=records[arm+'_trace'][t-1]
            assert (a,b,c,d,r)==(done,(old-done if service else 0),visible,slots,
                                  done*128+(done-done.bit_count())*32)
            assert p>0
    return worst


def check(pack,case,records,truth):
    worst=0.
    for h,(z,_) in enumerate(heads(pack,case)):
        np.testing.assert_allclose(reference(z),truth[h],atol=1e-10,rtol=0)
        worst=max(worst,rebuild(z,{k:v[h] for k,v in records.items()}))
    assert worst<=1e-10,worst
    return dict(largest=worst,queries=16*65*6)
