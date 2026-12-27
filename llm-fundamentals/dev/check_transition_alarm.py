"""Independent prefix totals from raw text. No sequential model state."""
import numpy as np


def independent(rows,trace,metrics):
    n=len(rows)
    text=np.where(rows==32,0,rows.astype(np.int64)-96)
    assert text.min()>=0 and text.max()<=26
    # Transposed index: by destination first, then source.
    ids=text[:,1:]*27+text[:,:-1]
    increment=np.zeros((n,729),np.int32)
    np.add.at(increment,(np.arange(n)[:,None],ids),1)
    prefix=np.zeros((n+1,729),np.int32)
    np.cumsum(increment,axis=0,out=prefix[1:])
    assert np.all(prefix.sum(axis=1)==128*np.arange(n+1))
    def score(w):
        joint=w.reshape(-1,27,27)
        probs=joint/joint.sum(1,keepdims=True)
        assert np.allclose(probs.sum(1),1.,rtol=0,atol=1e-13)
        return -np.log2(np.take_along_axis(probs.reshape(-1,729),ids,axis=1)).sum(1)
    base=score(.5+prefix[:-1])
    expected=np.zeros_like(trace)
    expected[:,0]=base
    for lane,origin in enumerate((128,136)):
        t=np.arange(n)
        birth=np.maximum(0,origin+16*((t-origin)//16))
        raw=prefix[birth].astype(float)+.5
        full=512*(raw/raw.sum(1)[:,None])+increment.cumsum(0,dtype=np.int32)-increment-prefix[birth]
        gain=base-score(full)
        gain[:origin]=0.
        expected[:,1+lane]=gain
        total=np.r_[0.,gain.cumsum()]
        expected[:,3+lane]=total[1:]-total[birth]
    error=float(np.max(np.abs(expected-trace)))
    assert error<1.e-7,error
    flag=(expected[:,3:] > 64).any(1)
    np.testing.assert_array_equal(flag,(trace[:,3:]>64).any(1))
    crossing=np.flatnonzero(flag)
    assert (int(crossing[0])+1 if len(crossing) else None)==metrics['first']
    return error
