"""Small positive, order, missing word and gradient checks."""
import unittest
import torch

from memory_pool import Vocabulary,Selector,weight,pool,split


class TestPooling(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(594)
        self.v=Vocabulary.__new__(Vocabulary)
        self.v.values=torch.randn(2,9,8)
        self.ids=torch.tensor([[[1,0,2,-1],[0,3,4,-1]],[[0,5,6,2],[0,7,8,2]]])

    def test_sensitivity(self):
        model=Selector(width=8)
        a,w=self.v.select(model,self.ids)
        b,_=self.v.select(model,self.ids.flip(-1))
        torch.testing.assert_close(a,b)
        self.assertTrue((w[0,:,:,-1]==0).all())
        c,_=self.v.select(model,self.ids.flip(0))
        torch.testing.assert_close(a,c.flip(0))
        a.square().mean().backward()
        self.assertTrue(model.net[0].weight.grad.norm()>0)
        self.assertTrue(self.v.values.grad is None)

    def test_oracle(self):
        gold=torch.tensor([[[1,2],[3,4]],[[5,6],[7,8]]])
        output=self.v.oracle(self.ids,gold)
        self.assertTrue(torch.equal(output[:,0],self.v.values[0][[1,5]]))
        self.assertTrue(torch.equal(output[0,1:],self.v.values[1][[2,3,4]]))
        self.assertFalse(torch.equal(output,self.v.oracle(self.ids,gold.flip(-1))))
        with self.assertRaises(ValueError):
            self.v.oracle(self.ids,gold+1)
        self.assertEqual(split("One fact. Another fact."),[["One","fact"],["Another","fact"]])


if __name__=="__main__":
    unittest.main()
