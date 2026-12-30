import unittest
import numpy as np

from subword_beam import check_case,tree,measure


class Test(unittest.TestCase):
    def test_control(self):check_case()

    def test_no_leaks(self):
        bank=np.random.default_rng(8).normal(size=(384,16))
        idx=tree.index(bank,'Grouped',0)
        a,ids=tree.search(bank[:4],idx,8)
        self.assertEqual(ids.shape,(4,24))
        self.assertEqual(a.shape,(4,78))
        queries=bank[:4].copy()
        plain=tree.dot(queries,bank,ids)
        unseen=np.ones(384,dtype=bool)
        unseen[ids]=False
        bank[unseen]=np.nan
        np.testing.assert_array_equal(plain,tree.dot(queries,bank,ids))

    def test_count(self):
        self.assertEqual(tree.cost(128),(254,384))
        self.assertEqual(tree.cost(1),(14,3))

    def test_sums(self):
        x=np.ones((384,8))
        a,b=tree.index(x,'Grouped',0)
        np.testing.assert_array_equal(a.ravel(),np.arange(384))
        np.testing.assert_allclose(b,1/np.sqrt(8),atol=.0001)


if __name__=='__main__':unittest.main()
