"""F289 CPU objective, gradient, partition and decision controls."""
import unittest
import numpy as np
import torch
import keep_reader as keep
from subword_preserve import decision


class Checks(unittest.TestCase):
    def test_partition(self):
        idx = keep.partition().reshape(8,1024,32)
        np.testing.assert_array_equal(idx[:,0].flatten(),np.arange(256))
        self.assertTrue((idx==idx[:,:1]).all())

    def test_schedule(self):
        from bridge_probe import schedule
        seen = schedule()[:,None]*256+keep.partition()
        np.testing.assert_array_equal(np.sort(seen.flatten()),np.arange(4096,1040*256))

    def test_weight(self):
        for both in (False,True):
            values = torch.tensor([1.,.5,2.,.25,1.],requires_grad=True)
            v = keep.average(values[0],list(values[1:3]),list(values[3:]) if both else None)
            self.assertEqual(v.item(),4.75 if both else 6.)
            v.backward()
            self.assertEqual(values.grad.tolist(),[1.]*5 if both else [1.,2.,2.,0.,0.])

    def test_descent(self):
        class Fake:
            def descend(self,x,depth):
                self.depth = depth
                return x,{}
        m = Fake()
        for d,k in ((1,16),(3,64)):
            t = torch.ones(2,k,dtype=torch.long)
            logits = torch.tensor([0.,1.]).repeat(k//4,8,1).requires_grad_()
            loss = keep.decode(m,logits,t)
            self.assertAlmostEqual(loss.item(),np.log1p(np.exp(-1)),places=6)
            self.assertEqual(m.depth,d)
            loss.backward()
            self.assertTrue((logits.grad[...,1]<0).all())

    def test_decision(self):
        for bad in ['none','variance','old','new','direction','margin','donor','rate']:
            stats = dict(forward=.5 if bad=='direction' else .55,backward=.65,
                         estimate=.599 if bad=='rate' else .60)
            view = dict(key=dict(two=stats),spread={'q':dict(collapsed=bad=='variance')})
            r = {k:dict(token=.95 if len(k)==2 else .01) for k in ('on','nn','donor_on','donor_nn')}
            if bad in ('old','new','donor'):
                r[dict(old='on',new='nn',donor='donor_nn')[bad]]['token'] = .90
            ci = [-.05 if bad=='margin' else -.049,.02]
            passed = decision(view,r,dict(unprotected=dict(two=dict(ci95=ci))))
            self.assertEqual(passed['decision']=='success',bad=='none')
            self.assertEqual(passed['retention'],bad not in ('old','new','donor'))


if __name__=='__main__':
    unittest.main()
