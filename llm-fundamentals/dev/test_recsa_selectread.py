"""F573. Deterministic ties, budgets, padding boundaries and decision tests."""
import numpy as np
from recsa_selectread_data import top
from recsa_selectread_read import route,charge
from recsa_selectread_stats import verdict,accounting


def checks():
    eq = np.testing.assert_array_equal
    ids = np.array([[3,2,1],[4,5,6]])
    choices,delta = top(ids,np.array([[1.,1.,1.],[7.,9.,6.]]))
    eq(choices,[[3,2],[5,4]])
    eq(delta,[0.,2.])
    x = np.full(128,np.log(3.))
    x[64:97] = np.nextafter(x[64],np.inf)
    m = route(x)
    eq(m['Gap'],np.r_[np.ones(64,bool),np.zeros(33,bool),np.ones(31,bool)])
    eq(np.where(m['Half'])[0],np.r_[0:32,64,97:128])
    for k in ('Gap','Half'):
        counts = lambda z: m[z].reshape(-1,64).sum(1)
        eq(counts(k),counts('Random'+k))
        eq(m['Random'+k],route(x)['Random'+k])
        assert (m[k]!=m['Random'+k]).any()
    for n,b in [(0,0),(1,32),(32,32),(33,64)]:
        take = np.tile(np.arange(64)<n,2)
        obs = np.tile([n,b,*charge(64,b)],(2,1))
        z = accounting(take,obs)
        assert z['batches']['64']['padded']==b*2
    assert charge(1,0)==(382,224) and charge(1,1)==(637,352)
    d = {'work':accounting(m['First'],np.tile([0,0,*charge(64,0)],(2,1))),'retained':.95}
    e = dict(extra=[.001,0,.0019],harm=[.02],above90=[1.,.1])
    assert verdict(d,e)=='success'
    assert verdict(d,dict(e,extra=[.001,0,.002]))=='inconclusive'
    assert verdict(dict(d,retained=.949),e)=='negative'


if __name__=='__main__':
    checks()
    print('Choice ties, second-call decisions, budgets, padding and verdicts confirmed.')
