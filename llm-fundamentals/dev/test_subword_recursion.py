"""Small invariants for recursive packing, descent and early stopping."""
import unittest

import torch
from torch.nn import functional as F

from subword_recursion import altered, should_stop
from subword_tree import ARMS, Tree, objective


class RecursionTests(unittest.TestCase):
    def test_separate_roots(self):
        ids = torch.arange(2*64).view(2,64)
        for arm in ARMS:
            torch.manual_seed(33)
            model = Tree(arm)
            total,*scores = objective(model,ids)
            total.backward()
            self.assertGreater(model.levels.grad.norm(dim=-1).min().item(),0)
            with torch.no_grad():
                nodes = model.tree(ids)
                for d,r in enumerate(nodes):
                    self.assertEqual(r.shape,(16>>d,2,256))
                    self.assertTrue(torch.equal(r,r.half().float()))
                    z,parts = model.descend(r,d)
                    self.assertEqual(len(parts),d)
                    ce = F.cross_entropy(z.flatten(0,1),ids.ravel())
                    torch.testing.assert_close(ce,scores[d],atol=2e-4,rtol=1e-4)
                    y = model.descend(altered(r,1),d)[0]
                    torch.testing.assert_close(y,z.roll(8,0))
                    self.assertTrue(torch.equal(altered(r,2)[:,1],r[:,1]))
                    self.assertTrue(torch.equal(altered(r,3)[:,0],r[:,0]))

    def test_stop(self):
        good = [dict(acc=.95,shuffle=.1)]*4
        weak = [dict(acc=.6,shuffle=.1),dict(acc=.5,shuffle=.48)]*2
        self.assertFalse(should_stop({'5000':weak,'10000':good}))
        self.assertTrue(should_stop({'5000':weak,'10000':weak}))


if __name__=='__main__':
    unittest.main()
