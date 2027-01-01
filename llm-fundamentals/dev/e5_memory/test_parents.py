import unittest
import torch
import numpy as np

from .parents import Parent, Recursive, combine
from .test_quads import Bank
from .pairs import Pairs


class ParentsTest(unittest.TestCase):
    def test_zero_and_tails(self):
        torch.manual_seed(617)
        x = np.random.default_rng(617).normal(size=(17,768))
        x /= np.linalg.norm(x, axis=1,keepdims=True)
        m = Parent().eval()
        for k in (0,1,2,3,6,17):
            a, b = combine(x[:k]), combine(x[:k],m)
            np.testing.assert_allclose(a,b,atol=1e-6)
            if k%2:
                np.testing.assert_array_equal(b[-1],x[k-1].astype("f4"))
        with torch.no_grad():
            m.out.weight.normal_(std=.01)
        self.assertFalse(np.allclose(combine(x), combine(x,m)))
        swap = x[:16].reshape(8,2,-1)[:,::-1].reshape(-1,768)
        np.testing.assert_allclose(combine(x[:16],m), combine(swap,m),atol=1e-6)

    def test_access(self):
        bank = Bank(110)
        for order in ("Time","Group"):
            for model in (None,Parent().eval()):
                one = Recursive(bank,order,model)
                other = Pairs(bank,order)
                for n in (0,1,2,3,4,5,16,17,63,64,65,70,90):
                    for s in (one,other):
                        for j in range(len(s.records),n):
                            s.observe(str(j))
                        s.flush()
                    for q in ("0","109",str(max(n-1,0))):
                        one.limit = 10000
                        want = other.ask(q,4)
                        want["reads"] += (n+3)//4
                        self.assertEqual(one.ask(q,4),want)
                        one.limit = 16
                        got = one.ask(q,4)
                        if n<=64:
                            self.assertEqual(got,want)
                        self.assertLessEqual(got["reads"],(n+3)//4+48)
                        self.assertTrue(all(1<=v<=n for v in got["ranking"]))

    def test_only_top_damaged(self):
        for model in (None,Parent().eval()):
            s = Recursive(Bank(80),"Time",model)
            for j in range(80):
                s.observe(str(j))
            s.flush()
            self.assertEqual(s.ask("76",4)["ranking"][0],77)
            s.messages[:] = np.roll(s.messages,1,axis=0)
            self.assertNotIn(77,s.ask("76",4)["ranking"])
            s.limit = 20
            self.assertEqual(s.ask("76",4)["ranking"][0],77)
