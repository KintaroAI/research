import unittest
import numpy as np

import attention_replay as a
from attention_progressive import roots, Search, select


class Budget(unittest.TestCase):
    def setUp(self):
        self.z = np.random.default_rng(182).normal(size=(713,3,8))
        self.p = a.Prefix(1024,8)
        self.p.extend(self.z[:,1:])
        self.q = self.z[-1,0]
        self.m = a.Memory(self.p,block=48,leaf=8)

    def test_cover(self):
        self.assertEqual(list(roots(7936,32)), [(0,4096),(4096,2048),(6144,1024),
                                                (7168,512),(7680,256)])
        self.assertEqual(list(roots(0,32)),[])
        with self.assertRaises(ValueError):
            list(roots(77,4))

    def test_steps(self):
        s = Search(self.q, self.m)
        flip = {x//8:29 for x,w in roots(self.m.cut,8)}
        for n in range(s.limit+1):
            before = list(s.opened)
            s.refine(n)
            self.assertEqual(s.opened[:len(before)],before)
            for mask in (None,flip):
                c=s.cells(mask)
                self.assertEqual(sum(c[:,1]==1),n*8)
                self.assertEqual(sum(c[:,1]),self.m.cut)
                y = a.attend(self.q,self.m,c,n)[0]
                if n == s.limit:
                    np.testing.assert_allclose(y,a.dense(self.q,self.z[:,1:])[1],atol=1e-13)
            if n==4:
                self.assertEqual(s.opened,Search(self.q,self.m).refine(n).opened)
        self.assertEqual(self.m.probe_tokens,0)

    def test_edges(self):
        s=Search(self.q,self.m,True).refine(3)
        self.assertEqual(s.opened,[s.limit-i for i in (1,2,3)])
        for n in [-1, 2, 4.5, s.limit+1]:
            with self.assertRaises(ValueError):
                s.refine(n)
        self.p.extend(self.z[:1,1:])
        with self.assertRaises(ValueError):
            s.refine(4)

    def test_plugin(self):
        r=a.evaluate(self.z,[30,371,712],{'Budget':select,'Full':'Full'},beam=60)
        np.testing.assert_allclose(r['Budget']['output'], r['Full']['output'],atol=1e-13)
        self.assertEqual(a.evaluate(self.z,[712],{'Budget':select},beam=4)
                         ['Budget']['exact_reads'][0],128)

    def test_ties(self):
        self.assertEqual(Search(self.q*0,self.m).refine(5).opened,list(range(5)))


if __name__=='__main__':
    unittest.main()
