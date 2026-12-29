import unittest
import torch
import search_last as last
from attention_tiles import tiled


class Lookup(unittest.TestCase):
    def setUp(self):
        gen=torch.Generator().manual_seed(186)
        self.z=torch.randn(1024,4,3,16,generator=gen,dtype=torch.float64)

    def test_tile(self):
        a=tiled(self.z,parts=8)[-1]
        b,ids=last.read(self.z,self.z[-1],'Shared',check=True)
        torch.testing.assert_close(a,b.flatten(),rtol=0,atol=1e-12)
        self.assertEqual(ids.shape,(4,4))

    def test_locators(self):
        m=torch.zeros(4,1024,dtype=torch.bool)
        m[:,[10,244,1022]]=True
        for arm,leaves in [('Marked',[0,7,22,23]),('Recent',[20,21,22,23])]:
            _,ids=last.read(self.z,self.z[-1],arm,m,check=True)
            self.assertTrue(torch.equal(ids.sort(-1).values,torch.tensor(leaves).expand(4,-1)))

    def test_endpoint(self):
        full=last.read(self.z,self.z[-1],'AllFinal')[0]
        for arm in ['Shared','Fresh','Recent']:
            y,ids=last.read(self.z,self.z[-1],arm,beam=24,check=True)
            torch.testing.assert_close(full,y,rtol=0,atol=1e-12)

    def test_old_row_ignored(self):
        current=self.z[-1].clone()
        for name in ('Shared','Fresh','Recent','AllFinal'):
            z=self.z.clone()
            z[-1]=torch.nan
            y,_=last.read(z,current,name,check=True)
            self.assertTrue(torch.isfinite(y).all())


if __name__=='__main__':
    unittest.main()
