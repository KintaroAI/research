"""F291 CPU byte, tie, isolation, surrogate and decision checks."""
import unittest
import numpy as np
import torch
import audit291 as audit
import dictionary_root as root


def boundaries(device):
    a = np.arange(4096).reshape(-1,32)
    code = np.stack([a,4095-a],axis=1)
    w = root.serialize(code)
    assert w.dtype==np.uint8 and w.shape==(128,96)
    np.testing.assert_array_equal(audit.unpack(w),code)
    np.testing.assert_array_equal(root.parse(w),code)
    table = torch.zeros(4096,32,8,device=device)
    x = torch.ones(2,2,256,device=device)
    assert not root.choose(x,table).any()
    table[18:20,:,0] = 1
    assert (root.choose(x,table)==18).all()
    table[-1,:,0] = 2
    assert (root.choose(x,table)==4095).all()
    assert not root.choose(0*x,table).any()


class Tests(unittest.TestCase):
    def test_ends(self):
        boundaries('cpu')

    def test_fields(self):
        w = np.arange(384,dtype='u1').reshape(4,96)
        x = root.replace(w,0)
        self.assertTrue((root.parse(x)[:,1]==root.parse(w)[:,1]).all())
        np.testing.assert_array_equal(root.replace(x,1),np.roll(w,2,axis=0))
        np.testing.assert_array_equal(root.replace(x,0),w)
        for width in (95,97):
            with self.assertRaises(AssertionError):
                root.parse(np.zeros((4,width),dtype='u1'))

    def test_grad(self):
        torch.manual_seed(1)
        m = root.Dictionary('Fixed')
        x = torch.randn(4,2,256,requires_grad=True)
        a = m.convert(x)
        a.sum().backward()
        self.assertIsNone(m.base.table.weight.grad)
        torch.testing.assert_close(x.grad,torch.ones_like(x))
        m.policy = 'Learned'
        b = m.convert(x)
        self.assertTrue(torch.equal(a,b))
        b.sum().backward()
        self.assertGreater(m.base.table.weight.grad.norm().item(),0)
        self.assertFalse(m.base.table.weight.grad[:root.FIRST].any())

    def test_occupancy(self):
        a = np.zeros((16,2,32),dtype='i8')
        a[:,0,0] = np.arange(16)
        z = audit.occupancy(a)
        self.assertEqual(z['constant'],63)
        self.assertEqual(z['entropy'],4)

    def test_decision(self):
        row = dict(acc=.90,shuffle=.01,constant=0)
        gaps = {k:dict(ci95=[.01,.04]) for k in ('Fixed','Hybrid')}
        self.assertTrue(audit.success(row,gaps))
        for k,v in [('constant',1),('acc',.89),('shuffle',.61)]:
            self.assertFalse(audit.success(dict(row,**{k:v}),gaps))
        gaps['Fixed']['ci95'][0] = 0.
        self.assertFalse(audit.success(row,gaps))


if __name__=='__main__':
    unittest.main()
