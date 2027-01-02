import unittest
import numpy as np

from .budget import WIDTHS
from .budget_gate import boundary, tied
from .flat import dot, rank
from .routing import search
from .verify_route import means, descend, READS


class TestBudget(unittest.TestCase):
    def test_boundary(self):
        for a in ("Early", "Late"):
            boundary(a)

    def test_ragged(self):
        for n in [1,17,31,32,33,65,255,257,319,320,321]:
            tied(n)

    def test_replay(self):
        rng = np.random.default_rng(623)
        for n in [15,32,67,169,257,319,320,321,877]:
            x = rng.standard_normal((n,768),dtype=np.float32)
            x /= np.linalg.norm(x,axis=1,keepdims=True)
            order = rng.permutation(n)
            first = [np.minimum.reduceat(order,np.arange(0,n,w)) for w in (2,4,8)]
            owner = np.arange(n)//4+1
            stack = means(x[order])
            q = x[-1]
            for arm,widths in WIDTHS.items():
                r = search(x,order,owner,stack,first,q,4,1,widths=widths)
                stages,t = descend(order.tolist(),stack,q,1,widths)
                ids = np.array(sorted(stages[-1]))
                self.assertEqual(r["ranking"],rank(ids,dot(x[ids],q),owner,4))
                self.assertEqual(r["reads"],sum(t[k] for k in READS))
                self.assertEqual(len(ids),r["candidates"])
                if arm=="A":
                    self.assertEqual(r,search(x,order,owner,stack,first,q,4,1))
