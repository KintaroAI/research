import unittest
import numpy as np
import torch
import transferread_head as h


class TestHead(unittest.TestCase):
    def test_placement(self):
        text=np.arange(5120)
        idx=np.arange(512)
        rows,mask=h.placements(idx,text)
        self.assertEqual(mask.sum(),256)
        for m,z in enumerate(([24,40,56,72],[0,32,64,96])):
            self.assertTrue(((rows[mask==m,:,0]-idx[mask==m,None])==z).all())

    def test_duplicate(self):
        a,b=[h.make('cpu',s) for s in ('One','Joint')]
        x=torch.randn(20,4,512)
        torch.testing.assert_close(b.ff(x),a.ff(x))
        out=b.logits(x).view(len(x),2,24)
        g,z=a.terms(x)
        for v in out.unbind(1):torch.testing.assert_close(g+z,v)
        self.assertNotEqual(b.ff[-1].weight.data_ptr(),b.second.weight.data_ptr())
        y=[v.detach().numpy() for v in b.outputs(x)]
        scores,order,dist=h.combine(y)
        np.testing.assert_allclose(scores,out.detach().numpy(),atol=1.e-6)
        np.testing.assert_allclose(order,scores[:,0]+np.log(2),atol=1.e-6)
        np.testing.assert_allclose(dist[:,0],dist[:,1])

    def test_permutation(self):
        m=h.make('cpu','Joint')
        x=torch.randn(1,4,512)
        logits=m.logits(x[:,h.prior.PATHS].reshape(24,4,512)).view(24,2,24)
        ranks=logits.logsumexp(1).argmax(1).numpy()
        paths=h.prior.PATHS[np.arange(24)[:,None],h.prior.PATHS[ranks]]
        self.assertTrue((paths[0]==paths).all())

    def test_thresholds(self):
        self.assertEqual(h.rule(.05,-.019,.01,-.019,.1,.02),'success')
        self.assertEqual(h.rule(.05,0,0,-.01),'inconclusive')
        self.assertEqual(h.rule(.05,0,.01,0,.099,.01),'negative')
        self.assertEqual(h.rule(.05,-.021,.01,0),'negative')


if __name__=='__main__':unittest.main()
