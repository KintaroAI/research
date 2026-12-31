"""F556. Check timing of weights, support boundaries and sequence cost bounds."""
import numpy as np
from recsa_nested_mix import mix,decision


def tests():
    rng=np.random.default_rng(5561)
    a,b=rng.uniform(.01,14,(2,128,128))
    for horizon in (32,128):
        price,w=mix(a,b,.25,horizon)
        before=np.arange(128)[None]<np.arange(128)[:,None]
        c,d=mix(np.where(before,a,12.),np.where(before,b,9.),.25,horizon)
        np.testing.assert_array_equal(price[before],c[before])
        np.testing.assert_array_equal(np.diag(w),np.diag(d))
        x,y=[np.cumsum(z.reshape(-1,horizon),axis=1) for z in (a,b)]
        correct=-np.logaddexp2(np.log2(.75)-x,-2-y)
        np.testing.assert_allclose(price.reshape(-1,horizon).cumsum(1),correct,atol=1e-11)
        np.testing.assert_array_equal(w[:,::horizon],.25)
    table=dict(gain=[.020,.001],specific=[.010,.002],far=[.010,.003],adjacent=[.010,.008],
               intact=[-.005,-.005],removed=[0.,-.005])
    assert decision(table)=='success'
    for k,(v,s) in table.items():
        assert decision(dict(table,**{k:[v-.0001 if v else -.006,s]}))=='negative'
        assert decision(dict(table,**{k:[v,0. if v>0 else -.006]}))=='inconclusive'


if __name__=='__main__':
    tests()
    print('F556 decision, mixture and causal checks passed.')
