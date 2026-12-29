import unittest
import torch
from attention_exception import ARMS,tile,split
from attention_tiles import tiled


class ExceptionTest(unittest.TestCase):
    def setUp(self):
        self.z=torch.randn(1024,4,3,16,generator=torch.Generator().manual_seed(188),dtype=torch.float64)

    def test_baseline(self):
        for n in (8,16):
            got=tile(self.z,'Time'+str(n))[0]
            torch.testing.assert_close(got,tiled(self.z,parts=n),atol=1e-12,rtol=0)

    def test_no_future(self):
        other=self.z.clone()
        other[923:]*=-5.
        for arm in ARMS:
            y=tile(self.z,arm)[0]
            torch.testing.assert_close(y[:923],tile(other,arm)[0][:923],atol=0,rtol=0)

    def test_outlier(self):
        kv=torch.zeros(2,1024,2,16)
        kv[:,5,0]=3.
        kv[:,3,1]=-2.
        for arm,want in [('Key',5),('Value',3)]:
            buf,ix=split(kv,16,arm)
            self.assertTrue(torch.all(ix[:,0]==want))
            torch.testing.assert_close(buf[:,0]+15*buf[:,1],kv[:,:16].sum(1))

    def test_exact_when_uniform(self):
        self.z[:,:,1]=0
        ref=self.z[:,:,2].cumsum(0)/torch.arange(1,1025).view(-1,1,1)
        for arm in ARMS:
            torch.testing.assert_close(tile(self.z,arm)[0],ref.flatten(1),atol=1e-12,rtol=0)


if __name__=='__main__':
    unittest.main()
