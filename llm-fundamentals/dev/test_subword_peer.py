"""F428. CPU tests independent of archived training and test stories."""
import copy
import unittest
import torch
from subword_model import Reader
from subword_tree import Tree
import peer_protocol as peer


class TestPeer(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4281)
        self.lm={k:Reader(layers=1).requires_grad_(False) for k in 'AB'}
        self.w={'Split':Tree('Mean').requires_grad_(False)}
        self.ids=torch.arange(64).reshape(4,16)

    def test_order(self):
        a,b=[self.lm[k].table(self.ids) for k in 'AB']
        w=self.w['Split'].base.table(self.ids)
        for k,u,v in [('AA',a,a),('BB',b,b),('AB',a,b),('BA',b,a),('WB',w,b)]:
            z=peer.raw(k,self.lm,self.w,self.ids)
            torch.testing.assert_close(z[:,0],u[:,:15].mean(1))
            torch.testing.assert_close(z[:,1],v[:,15])

    def test_literal(self):
        x=self.ids.clone()
        x[:,15]+=128
        before,after=[peer.pack('AB',self.lm,self.w,z,torch.tensor([1.2,1.]))
                      for z in (self.ids,x)]
        self.assertTrue(torch.equal(before[:,0],after[:,0]))
        self.assertFalse(torch.equal(before[:,1],after[:,1]))
        self.assertTrue(torch.equal(after[:,1],self.lm['B'].table(x[:,15]).half()))

    def test_gate(self):
        item={k:dict(mean=.02,ci95=[.01,.03]) for k in ('W','ending','neither','own')}
        data={'AB':item,'BA':copy.deepcopy(item)}
        self.assertEqual(peer.verdict(data,data),'success')
        data['BA']['own']=dict(mean=-.01,ci95=[-.02,0.])
        self.assertEqual(peer.verdict(data,data),'inconclusive')
        data['AB']['W']['mean']=.019
        self.assertEqual(peer.verdict(data,data),'negative')

    def test_calibration(self):
        x=self.ids.repeat(1024,1)
        # Rescale A's table to check that the ordering of RMS ratios matters.
        self.lm['A'].table.weight.copy_(self.lm['B'].table.weight*5.)
        factor=peer.factor('AB',self.lm,self.w,x)
        torch.testing.assert_close(factor,torch.tensor([.2,1.]))
        p=peer.pack('AB',self.lm,self.w,self.ids,factor)
        torch.testing.assert_close(p,peer.raw('BB',self.lm,self.w,self.ids).half(),atol=1.e-5,rtol=0.)


if __name__=='__main__':
    unittest.main()
