import unittest
import torch
import numpy as np
import recsa_vote as vote


class Nominations(unittest.TestCase):
    def test_bounds(self):
        vote.controls()

    def test_recent(self):
        a = torch.tensor([[.4,.3,.2,.1],[.1,.2,.4,.3]],dtype=torch.double)
        table = np.array([0,1,2,1])
        ids = np.zeros((2,1024),int)
        ids[0,0] = ids[0,-33] = 3
        ids[1,-32] = 2
        x = vote.extract(a,a,np.array([1,2]),ids,table)
        np.testing.assert_array_equal(x[:,4:],[[0,1,1],[1,0,0]])
        np.testing.assert_array_equal(x[:,1],[1,1])
        np.testing.assert_allclose(x[:,0],np.log([.5,4/9]))

    def test_zero_gate(self):
        p = torch.tensor([[.1,.2,.7]],dtype=torch.double)
        q = torch.tensor([[.1,.9,0.]],dtype=torch.double)
        self.assertTrue(torch.equal(vote.blend(p,q,torch.tensor([False,True,True]),p.new_zeros(1)),p))


if __name__=='__main__':
    unittest.main()
