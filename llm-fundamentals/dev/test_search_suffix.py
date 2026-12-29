import unittest
import numpy as np
import torch
import search_suffix as s


class Suffix(unittest.TestCase):
    def test_causal_attention(self):
        k,v=torch.randn(2,3,11,8),torch.randn(2,3,11,8)
        for name in ('1','2','4','11','Skip'):
            i=torch.tensor(s.positions(name,11))
            q=torch.randn(2,3,len(i),8)
            got=s.exact(q,k,v,i,name=='Skip')
            ref=s.exact(q,k,v,i,name=='Skip',True)
            torch.testing.assert_close(got,ref,atol=2e-6,rtol=1e-5)

    def test_cost(self):
        self.assertEqual(s.cost('Skip'),4094)
        self.assertEqual(s.cost('2'),4095)
        self.assertEqual(s.cost('2048'),2098176)
        with self.assertRaises(ValueError):
            s.positions(0,16)

    def test_retry(self):
        x=np.zeros((4,4,256))
        for i in range(4):
            x[i,i,9]=20
            x[i,i+1:]=np.nan
        np.testing.assert_array_equal(s.stopping(x),np.arange(4))

    def test_decision(self):
        all_pass={str(n):dict(passed=(n>=32)) for n in s.LENGTHS}
        first={'report':dict(arms=all_pass)}
        self.assertEqual(s.decision({'a':first,'b':first})['decision'],'success')
        second={'extra':dict(arms={str(n):dict(passed=(n>=128)) for n in s.LENGTHS})}
        self.assertEqual(s.decision({'a':first,'b':second})['decision'],'inconclusive')


if __name__=='__main__':
    unittest.main()
