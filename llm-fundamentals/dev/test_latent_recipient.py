"""CPU tests for F191 messages and exact byte comparisons."""
import unittest
import numpy as np
import torch
import latent_recipient as r


class TestRecipient(unittest.TestCase):
    def test_novel(self):
        train = np.arange(23,dtype=np.uint8)
        report = np.stack([train[1:9], train[-8:], train[0:8], train[0:8][::-1]])
        np.testing.assert_array_equal(r.novel(train, report), [False,False,False,True])

    def test_score(self):
        a = np.zeros((2,8), np.uint8)
        b = a.copy()
        b[0,7] = 255
        self.assertEqual(r.accuracy(a,b), dict(byte=15/16,exact=.5,slots=[1.]*7+[.5],groups=2))

    def test_dependence(self):
        a,b = r.init(),r.init()
        x = torch.randn(3,256)
        z = a(x)
        self.assertEqual(z.shape,(3,8,256))
        torch.testing.assert_close(z,b(x))
        torch.testing.assert_close(z[1:],b(x[1:]))
        self.assertFalse(torch.equal(z[0],z[1]))
        with self.assertRaises(ValueError):
            a(x[:,None])

    def test_gates(self):
        def case(score, exact, shifted):
            return dict(unseen=dict(normal=dict(byte=score,exact=exact),shifted=dict(byte=shifted)))
        results = dict(Mean=case(.41,0.,0.), Set=case(.53,.01,.06), Ordered=case(.79,.1,.08))
        self.assertEqual(r.decision(results)['decision'],'success')
        results['Ordered'] = case(.79,.09,.08)
        self.assertEqual(r.decision(results)['decision'],'inconclusive')
        results['Ordered'] = case(.79,.11,.51)
        self.assertEqual(r.decision(results)['decision'],'negative')


if __name__ == '__main__':
    unittest.main()
