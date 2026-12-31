import unittest

from memory_alternatives import compare_binary
from memory_panels import lookup, panels, reference, truth, WIDTHS, winner
import torch
from memory_route import fit, follow


class Width(unittest.TestCase):
    def test_panels(self):
        for k in WIDTHS:
            for fresh in (False, True):
                rows = list(panels(k, fresh, True))
                self.assertEqual(len(rows), 16*4*k)
                for row in rows:
                    x, y = reference(row)
                    i, j, name = truth(row)
                    self.assertEqual(x[i][1], row["query"])
                    self.assertEqual(x[i][0], y[j][0])
                    exact, wrong = lookup(row["query"], x, y)
                    self.assertEqual(name, exact)
                    self.assertNotEqual(wrong, name)
                for i in range(0,len(rows),4*k):
                    owners = [truth(r)[2] for r in rows[i:i+4*k:k]]
                    self.assertEqual(owners[0],owners[3])
                    self.assertNotIn(owners[0],owners[1:3])

    def test_double_inversion(self):
        compare_binary()
        for k in (2,4,8):
            query = torch.eye(k)[:,:,None].repeat(1,1,2)
            pairs = torch.eye(k)[None,:,:,None,None].repeat(k,1,1,2,2)
            answers, first = follow((query,pairs),-torch.ones(6))
            self.assertTrue(torch.all(first.diagonal()<1/k))
            self.assertTrue(torch.all(answers.diagonal()>1/k))
            if k==2:
                self.assertTrue(torch.equal(answers.argmax(1),torch.arange(k)))

    def test_ties(self):
        self.assertIsNone(winner([1,1,0]))
        self.assertEqual(winner([0,1,0]),1)

    def test_equal_zero(self):
        torch.manual_seed(600)
        inputs = torch.randn(40,2,2),torch.randn(40,2,2,2,2)
        labels = torch.arange(40)%2
        a,_ = fit(inputs,labels,steps=3)
        b,_ = fit(inputs,labels,steps=3,initial=0.)
        self.assertTrue(torch.equal(a,b))


if __name__=="__main__":
    unittest.main()
