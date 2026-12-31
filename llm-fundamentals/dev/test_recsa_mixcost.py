"""F565. Tie order, budgets, duplicate removal and decision boundaries."""
from types import SimpleNamespace
import unittest

import numpy as np

import recsa_mixcost_index as index
import recsa_mixcost_timing as timing

eq=np.testing.assert_array_equal


def checks(lib):
    q=np.ones((2,128),'f2')
    state=SimpleNamespace(key=np.ones((49152,128),'f2'),ids=np.arange(49151,-1,-1,dtype='i4').reshape(-1,3),
                          layers=[np.ones((16384>>i,128),'f2') for i in range(15)])
    tree=index.Tree(lib,state)
    for width in (29,64):
        top,seen,counts=tree.query(q,width)
        ref=tree.query(q,width,True)
        eq(counts,np.tile(index.SIZES[width],(2,1)))
        eq(seen[0],state.ids[:width].ravel())
        eq(top[0],np.sort(seen[0])[:16])
        for a,b in zip((top,seen,counts),ref,strict=True):
            eq(a,b)
    assert tree.nodes.nbytes==32767*256
    assert all(np.shares_memory(a,tree.nodes) for a in state.layers)
    a=np.arange(16,dtype='i4')[None]
    b=np.array([[0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30]],'i4')
    eq(timing.search.alternate(a,a),a)
    eq(timing.search.alternate(a,b),[[0,1,2,4,3,6,8,5,10,12,7,14,16,9,18,20]])
    ratio=dict(Wide=.95,Even=1.25,RareKeys=1.25,NumPyMix=.95)
    summary=dict(Mix=dict(ratio=ratio))
    assert timing.verdict(summary)==dict(decision='success',optimized='success')
    for k in ratio:
        value=ratio[k]
        ratio[k]=np.nextafter(value,2.)
        z=timing.verdict(summary)
        assert (z['optimized']=='negative')==(k=='NumPyMix')
        assert (z['decision']=='negative')==(k!='NumPyMix')
        ratio[k]=value


class Checks(unittest.TestCase):
    def test_boundaries(self):
        lib,_=index.compile_module()
        checks(lib)


if __name__=='__main__':
    unittest.main()
