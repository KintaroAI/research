"""F554. Test causal placement, sequential fallback and boundary decisions."""
import numpy as np
from recsa_reconnect_data import inputs,plan,START,BANK
from recsa_reconnect_stats import check,mixture


def tests():
    addresses=np.array([[0,1560,8320,BANK-1]])
    parts=plan(addresses)
    x=np.arange(16385)[None]
    t=inputs(x,parts['Tree'])
    np.testing.assert_array_equal(t[:,0],[0,1500,8260,BANK-128])
    np.testing.assert_array_equal(t[:,128],START-32)
    np.testing.assert_array_equal(t[:,-1],START+31)
    assert (t[:,:128]<BANK).all()
    rng=np.random.default_rng(5541)
    a,b=rng.random((2,6,128))*9
    y,_=mixture(a,b,128)
    np.testing.assert_allclose(y.sum(1),1-np.logaddexp2(-a.sum(1),-b.sum(1)))
    b[:,1:]=0
    z,_=mixture(a,b,128)
    np.testing.assert_array_equal(y[:,0],z[:,0])
    c=dict(gain=[.02,.01],Intact=[-.005,-.005],Removed=[-.005,-.005],
           specific=[.01,.001],adjacent=[.01,.002],far=[.01,.002])
    assert check(c,False)=='success'
    assert check(dict(c,gain=[.019,.001]),False)=='negative'
    assert check(dict(c,Removed=[0.,-.006]),True)=='inconclusive'
    assert check(dict(c,far=[.011,0]),False)=='inconclusive'
    assert check(dict(c,far=[.009,.001]),True)=='success'


if __name__=='__main__':
    tests()
    print('F554 placement, displaced addresses, normalization, fallback and decision tests passed.')
