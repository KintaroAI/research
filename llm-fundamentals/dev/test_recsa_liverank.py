"""F557. Check tie order, folded cosine and hard budget boundaries on CPU."""
import unittest

import numpy as np

import recsa_liverank_select as route
import recsa_liverank_timing as timing


def test_boundary():
    ids=np.arange(15,-1,-1)[None]
    scores=np.zeros((1,16))
    np.testing.assert_array_equal(route.best(ids,scores),[[15,14]])
    scores[0,13]=scores[0,14]=1.
    np.testing.assert_array_equal(route.best(ids,scores),[[2,1]])
    keys=np.tile([1.,2.],(16,1))
    keys[3]=[1.,0.]
    keys[9]=[4.,3.]
    sim=route.exact(ids,keys,np.array([[10.,0.]]))
    np.testing.assert_array_equal(route.best(ids,sim),[[3,9]])
    one={'Recomputed-Shared':dict(ratio=dict(Exact=1.25))}
    sizes=dict(Cached=dict(halves=24*2**20),Exact=dict(halves=0),Recomputed=dict(halves=0))
    assert timing.verdict({'478':one,'542':one},{1:sizes})['decision']=='success'
    one['Recomputed-Shared']['ratio']['Exact']=np.nextafter(1.25,2.)
    assert timing.verdict({'478':one},{1:sizes})['decision']=='negative'
    one['Recomputed-Shared']['ratio']['Exact']=1.
    sizes['Recomputed']['halves']=1
    assert timing.verdict({'542':one},{1:sizes})['decision']=='negative'
    sizes['Recomputed']['halves']=0
    sizes['Cached']['halves']-=1
    assert timing.verdict({'478':one},{1:sizes})['decision']=='negative'
    assert len(timing.KEYS)==len(set(timing.KEYS))==9


class Cases(unittest.TestCase):
    def test_boundaries(self):
        test_boundary()


if __name__=='__main__':
    unittest.main()
