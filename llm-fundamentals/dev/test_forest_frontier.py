import unittest

import numpy as np
import torch

import forest_frontier as study

tree = study.tree


class Tests(unittest.TestCase):
    def test_binary_carry(self):
        self.assertEqual(tree.cover(7,'Roots'),[(2,0),(1,2),(0,6)])
        self.assertEqual(tree.cover(8,'Roots'),[(3,0)])
        self.assertEqual(tree.cover(8,'Recent'),[(2,0),(1,2),(0,6),(0,7)])
        self.assertEqual(tree.cover(8,'Old'),[(0,0),(0,1),(1,1),(2,1)])
        self.assertEqual(max(study.immutability(62)),0)

    def test_budget(self):
        with study.front.readers():
            ref = study.fold.work(8192,'Fold128')['total']
            for a in tree.TREES:
                self.assertEqual(study.check_layout(62,a),62)
                cost = tree.work(8192,a)
                self.assertEqual(cost['rectangles'],ref['rectangles'])
                if a!='Roots':
                    self.assertEqual(cost['legal'],ref['slots'])

    def test_causal_rows(self):
        g = torch.Generator().manual_seed(230)
        qkv = torch.randn(2,128*12,2,3,4,generator=g,dtype=torch.float64)
        changed = qkv.clone()
        changed[:,1160:] += 3
        for a in tree.TREES:
            for w in (1,4):
                y = tree.attend(qkv,w,a)
                self.assertTrue(torch.equal(y[:,:1160],tree.attend(changed,w,a)[:,:1160]))
                for b,i in ((0,377),(1,1161),(0,1488)):
                    oracle = study.audit230.direct_row(qkv[b].numpy(),w,a,i)
                    np.testing.assert_allclose(y[b,i],oracle,rtol=0,atol=1e-12)


if __name__=='__main__':
    unittest.main()
