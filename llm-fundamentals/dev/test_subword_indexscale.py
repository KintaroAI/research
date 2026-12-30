import unittest
import numpy as np

import scale_probe as probe
import scale_index as tree


class Scaling(unittest.TestCase):
    def test_scores(self):probe.controls()
    def test_depth(self):
        self.assertEqual(tree.cost(384,8),(78,24))
        self.assertEqual(tree.cost(98304,16),(382,48))
        self.assertRaises(AssertionError,tree.height,382)

    def test_ignored(self):
        bank=np.random.default_rng(8).normal(size=(1536,16))
        q=bank[:12].copy()
        idx=tree.construct(bank,'Grouped')
        path,found=tree.query(q,idx,4)
        a=tree.beam.dot(q,bank,found)
        keep=np.ones(len(bank),bool)
        keep[found]=False
        bank[keep]=np.nan
        np.testing.assert_array_equal(a,tree.beam.dot(q,bank,found))
        unused=np.ones(len(idx[1]),bool)
        unused[path-2]=False
        idx[1][unused]=np.nan
        np.testing.assert_array_equal(found,tree.query(q,idx,4)[1])

    def test_ties(self):
        bank=np.ones((384,1))
        q=bank[:2]
        cut=probe.truth(q,bank)
        np.testing.assert_allclose(cut[:,1],10/384)
        np.testing.assert_allclose(cut[:,0],1.)


if __name__=='__main__':unittest.main()
