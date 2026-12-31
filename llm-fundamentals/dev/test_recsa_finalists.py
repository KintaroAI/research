"""F551. Verify paired gains and separate support safeguards."""
import numpy as np
from recsa_finalists_eval import judge,effect


def tests():
    c={k:[.003,.0001] for k in ('present','balanced','original','forced')}
    c.update(missing=[-.001,-.0019],harm=[.02,-.03])
    assert judge(c,'Fold')=='success'
    assert judge(dict(c,balanced=[.0014,.001]),'Fold')=='negative'
    assert judge(dict(c,balanced=[.0014,.001]),'Rare')=='success'
    assert judge(dict(c,missing=[-.001,-.002]),'Rare')=='inconclusive'
    assert judge(dict(c,forced=[.001,0.]),'Rare')=='inconclusive'
    assert judge(dict(c,harm=[.021,-.001]),'Rare')=='negative'
    x=np.arange(7.)
    r=effect(dict(a=x,b=-x),np.random.default_rng(5511).integers(0,7,(600,7)))
    np.testing.assert_allclose(r['a'],-np.asarray(r['b'])[[0,2,1]])


if __name__=='__main__':
    tests()
    print('F551 paired intervals, thresholds and missing safeguards passed.')
