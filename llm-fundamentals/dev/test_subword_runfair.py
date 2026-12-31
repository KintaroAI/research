"""F455. Check the actual budget rule and compare carry states with exhaustive routes."""
import unittest

import numpy as np

from test_subword_runs import geometry, Controls as CostControls
from test_subword_padfold import Controls as CopyControls
import runfair_tree as tree
import runstream_tree as rt

eq = np.testing.assert_array_equal


class Controls(unittest.TestCase):
    def test_select(self):
        kids = np.arange(8,dtype='i4')[None,:]
        score = -kids.astype(float)
        balanced = np.array([[0,4,2],[4,8,2]],'i4')
        eq(tree.select(score,kids,1,balanced,4),[[0,1,4,5]])
        eq(tree.select(score,kids,1,[],4),[[0,1,2,3]])
        eq(tree.select(score*0,kids,1,balanced,4),[[0,1,4,5]])
        scarce = np.array([[0,7,2],[7,8,2]],'i4')
        eq(tree.select(score,kids,1,scarce,4),[[0,1,2,7]])
        score[0,6] = 1.
        eq(tree.select(score,kids,1,balanced,4),[[6,0,1,4]])
        eq(tree.select(score,kids,1,balanced,8),[[6,0,1,2,3,4,5,7]])

    def test_schedules(self):
        rng = np.random.default_rng(455)
        text = rng.integers(0,10000,(rt.SIZE,128),'u2')
        keys = rng.normal(size=(rt.SIZE,128)).astype('f2')
        for kind in ('Pages','Catch'):
            index = tree.make(kind)
            for n in (383,768,1153,6144,6145,12288,21504,24576):
                for j in range(index.n,n):
                    index.append(text[j],keys[j])
                eq(index.key[:n],keys[:n],strict=True)
                eq(index.text[:n],text[:n],strict=True)
                geometry(index)
                if n in tree.STOPS:
                    expected = [32,16,8] if n==21504 else [32,32] if kind=='Catch' else [64]
                    self.assertEqual([m//384 for _,m,_ in index.live()],expected)
                _,visits,pair = index.search(keys[:2],beam=rt.SIZE//3)
                eq(np.sort(visits),np.tile(np.arange(n),(2,1)))
                q = rt.unit(keys[:2])
                eq(pair,np.argsort(-(q[:,None]*keys[:n]).sum(-1),kind='stable')[:,:2])
                if not n%rt.BLOCK:
                    rule = tree.quotas(index)
                    for available in (rule,None):
                        path,opened,_ = tree.search(index,keys[:2],available)
                        self.assertEqual((path.shape[1],opened.shape[1]),rt.budget(n))
                        self.assertTrue(opened.max()<n)

    def test_reference(self):
        CostControls().test_limits()
        CopyControls().test_restore()
        self.assertEqual(rt.budget(21504),(992,192))
        self.assertEqual(rt.budget(24576),(1022,192))


if __name__=='__main__':
    unittest.main()
