"""F424. CPU tests of independent slots, literal passthrough and bounds."""
import unittest
import numpy as np
import torch
import anchor_protocol as task
from subword_model import Reader
from subword_tree import Tree
import listener_adapter as bridge


class TestAnchor(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4241)
        self.lm=Reader(layers=1).requires_grad_(False)
        self.w={'Split':Tree('Mean').requires_grad_(False)}
        self.x=torch.arange(64).reshape(4,16)

    def test_overlap(self):
        z=task.overlap(self.x)
        torch.testing.assert_close(z[0],torch.tensor([*range(8),*range(7,15)]))
        self.assertTrue((z[:,7]==z[:,8]).all())

    def test_cross(self):
        w=self.w['Split'].base.table(self.x)
        r=self.lm.table(self.x)
        for name in ('WR','RW','WW'):
            v=task.raw(name,self.lm,self.w,self.x)
            torch.testing.assert_close(v[:,0], (w if name[0]=='W' else r)[:,:15].mean(1))
            torch.testing.assert_close(v[:,1], (w if name[1]=='W' else r)[:,15])

    def test_permute(self):
        a,b=[task.raw(k,self.lm,self.w,self.x) for k in ('Pool','Permute')]
        torch.testing.assert_close(a,b[:,:,np.argsort(task.PERM)])
        torch.testing.assert_close(task.rms(a),task.rms(b))

    def test_direct(self):
        model=bridge.fresh(self.lm)
        msg=task.raw('PoolDirect',self.lm,self.w,self.x).half()
        z=task.read('PoolDirect',model,self.lm,msg,self.x[:,15])
        self.assertTrue(torch.equal(z[:,1],self.lm.table(self.x[:,15])))
        torch.testing.assert_close(z[:,0].norm(dim=1),torch.full((4,),model.length))
        z[:,0,0].sum().backward()
        self.assertTrue(all(v.norm()>0 for v in model.net[-1].weight.grad.chunk(2)))

    def test_gates(self):
        x={k:dict(mean=.02,ci95=[.01,.02]) for k in
           ('Pool','Split','Last','ending','strict','neither')}
        self.assertEqual(task.gate(x),'success')
        x['Pool']=dict(mean=-.02,ci95=[-.03,-.01])
        self.assertEqual(task.gate(x),'inconclusive')
        x['strict']['mean']=0.
        self.assertEqual(task.gate(x),'negative')


if __name__=='__main__':
    unittest.main()
