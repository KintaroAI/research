"""F449. Synthetic paired histories and damaged old messages."""
import unittest

import numpy as np
import torch

import chain_score as test
import subword_chain as exp


class TestChain(unittest.TestCase):
    def test_pairs(self):
        test.checks()

    def test_controls(self):
        x = torch.arange(8*64).reshape(8,64)
        for n in (2,3):
            y = exp.corrupt(x,n)
            self.assertTrue(torch.equal(y[:,15::16],x[:,15::16]))
            self.assertTrue(torch.equal(y[:,16*n:],x[:,16*n:]))
            self.assertTrue(torch.equal(y[:4,:15],x[4:,:15]))
            self.assertTrue(torch.equal(exp.corrupt(y,n),x))
        t = torch.randn(8,2,256)
        alt = exp.displace(t)
        self.assertTrue(torch.equal(alt[:4,0],t[4:,0]))
        self.assertTrue(torch.equal(alt[:,1],t[:,1]))
        self.assertTrue(torch.equal(exp.displace(alt),t))

    def test_marks(self):
        ids = np.zeros((4,88),int)
        ids[0,[0,1,15,17,18,19,32]] = [1,2,3,4,5,6,6]
        ids[0,64:72] = [1,1,2,3,4,5,6,7]
        ids[2,45] = 2
        freq = np.zeros(8,int)
        freq[4] = 400001
        alpha = np.ones(8,bool)
        alpha[5] = False
        mask = test.masks(ids,alpha,freq)
        np.testing.assert_array_equal(mask['early'][0],[1,0,0,0,0,0,0,0])
        np.testing.assert_array_equal(mask['new'][0],[0,0,0,0,0,0,0,1])

    def test_concat(self):
        blocks = [torch.full((8,2,256),n+1) for n in range(4)]
        broken = [torch.neg(v) for v in blocks[:3]]
        tail = torch.zeros(8,16,256)
        data = dict(exp.combine(blocks,broken,tail))
        self.assertEqual([v.size(1) for v in data.values()],[4,8,8,8,22,22])
        np.testing.assert_array_equal(data['Swap2'][0,:,0],[-1,-1,-2,-2,3,3,4,4])
        np.testing.assert_array_equal(data['4'][0,:,0],[1,1,2,2,3,3,4,4])
        self.assertTrue(torch.equal(data['Mixed'][:,6:],tail))
        self.assertTrue(torch.equal(data['MixedSwap'][:,6:],tail))

    def test_rules_and_replayed_intervals(self):
        from audit449 import verify_report
        def val(n):
            return np.full((128,16),float(n))
        prices = {k:val(3) for k in ('Raw8','Raw16','Raw22','Raw32','RawSwap2','RawSwap3')}
        prices['Raw64'] = val(2)
        for k in test.READERS:
            for name in ('1','2','4','Swap2','Swap3','Mixed','MixedSwap'):
                prices[k+name] = val(3)
        prices['Joint4'] = val(2.4)
        prices['JointMixed'] = val(2.2)
        m = np.broadcast_to(np.arange(8)<5,(128,8))
        r = test.assess(prices,dict(early=m,new=~m))
        self.assertEqual(r['primary'],{'Joint':'success','Predict':'negative'})
        self.assertEqual(r['mixed']['Joint'],'success')
        verify_report(prices,r,dict(effects=test.qualify(prices,m)),m,~m)


if __name__=='__main__':
    unittest.main()
