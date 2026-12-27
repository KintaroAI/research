"""Reconstruct one copy at every possible age by subtracting prefix counts."""
import numpy as np
from check_all_phases import restore_source


def recount(rows,after=0):
    n=len(rows)
    codes=np.where(rows==32,0,rows.astype(np.int64)-96)
    # Answers major, context minor.
    ids=codes[:,1:]*27+codes[:,:-1]
    hist=np.zeros((n,729),np.int32)
    np.add.at(hist,(np.arange(n)[:,None],ids),1)
    prefix=np.zeros((n+1,729),np.int32)
    np.cumsum(hist,axis=0,out=prefix[1:])
    counts=prefix.reshape(n+1,27,27).sum(1)
    np.testing.assert_array_equal(counts.sum(1),np.arange(n+1)*128)
    begin=max(after-32,0)
    t,pair=np.nonzero(hist[begin:])
    t+=begin
    col=pair%27
    weight=hist[t,pair]
    full=prefix[t,pair]
    den=counts[t,col]
    stable=(full+.5)/(den+13.5)
    test=np.zeros((n,32))
    for age in range(32):
        valid=t>=128+age
        time=t[valid]
        start=time-age
        scale=512/(start*128+.5*729)
        times=prefix[start,pair[valid]]
        mass=counts[start,col[valid]]
        p=((times+.5)*scale+(full[valid]-times))/((mass+13.5)*scale+(den[valid]-mass))
        assert np.all((p>0)&(p<=1))
        gain=np.bincount(time,weight[valid]*np.log2(p/stable[valid]),minlength=n)
        test[:,age]=gain
        if age:
            test[1:,age]+=test[:-1,age-1]
    return test[after:]


def verify(train,key,seed,order,boundary,whole,full):
    a,b=[restore_source(train,k,seed,order[k]) for k in key]
    rows=np.vstack((a[:boundary],b[:32]))
    # Prefix is identical across cuts. Check the whole prefix once per
    # permutation and independently check every distinct continuation.
    index=0 if full else boundary
    expected=recount(rows,index)
    error=float(np.abs(expected-whole[index:]).max())
    assert error<1e-7,error
    np.testing.assert_array_equal(expected>64,whole[index:]>64)
    return error
