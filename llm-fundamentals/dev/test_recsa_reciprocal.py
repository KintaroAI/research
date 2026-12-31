"""F536. A one-to-one label and a question-free bias choose differently."""
import numpy as np
from recsa_reciprocal_stats import choose,verdict
from recsa_openstats import change


def tests():
    z=np.zeros((8,8))
    r=dict(cos=z,prior=np.broadcast_to(np.arange(8),(8,8)),candidates=np.tile(np.arange(8),(8,1)))
    for arm in ('Joint','Random','Cluster'):
        r[arm+'_adjust']=np.eye(8)*10
        r[arm+'Swap_adjust']=np.roll(r[arm+'_adjust'],4,axis=0)
    scores=choose(r)
    for key,ref in [('Key',7),('Raw',0),('Cluster',np.arange(8)),('Combined',np.arange(8)),
                    ('CombinedSwap',np.roll(np.arange(8),4))]:
        np.testing.assert_array_equal(scores[key+'_id'],np.broadcast_to(ref,(8,)))
    def d(n,b,l):
        return dict(total=[n,b],later=[l])
    good=d(8,1,0)
    assert verdict(good,good)=='success'
    assert verdict(good,d(8,0,0))=='inconclusive'
    assert verdict(d(7,1,3),good)=='negative'
    assert verdict(good,d(8,1,-1))=='negative'
    a=np.arange(384)%2==0
    assert change(a,~a)['total']==[0,0.,0.]
    print('Planted matching, exchange, priors, paired sampling and decision checks passed.')


if __name__=='__main__':
    tests()
