import unittest
import torch

import prompt_retry as retry


class TestRetry(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(212)

    def test_two_limits(self):
        # A raw read exactly matches Dense on the saved keys. It cannot
        # restore even one strong match that earlier computation removed.
        z=torch.zeros(1,6,1,3,1,dtype=torch.double)
        z[:,0,:,1:]=1
        z[:,-1,:,0]=10
        broken=z.clone()
        broken[:,0,:,1]=0
        old=torch.zeros(1,6,1,dtype=torch.double)
        def result(x):
            return float(retry.access(x,old,torch.tensor([5]),1)[0,-1,0])
        self.assertGreater(result(z),.999)
        self.assertAlmostEqual(result(broken),1/6)

    def test_replacement(self):
        z=torch.randn(3,26,2,3,7,dtype=torch.double)
        before=torch.randn(3,26,14,dtype=torch.double)
        start=torch.tensor([2,5,6])
        for size in (0,1,4,20):
            y=retry.access(z,before,start,size)
            ref=retry.access(z,before,start,size,True)
            torch.testing.assert_close(y,ref,rtol=0,atol=1e-12)
            mask=(torch.arange(26)-start[:,None])
            self.assertTrue(torch.equal(y[(mask<0)|(mask>=size)],before[(mask<0)|(mask>=size)]))

    def test_packed(self):
        z=torch.randn(2,1024,2,3,8,dtype=torch.double)
        whole=retry.cheap(z,'Search')
        for i in range(2):
            torch.testing.assert_close(whole[i],retry.ae.tile(z[i],'Key')[0])
        z[:,455:]+=20
        torch.testing.assert_close(whole[:,:455],retry.cheap(z,'Search')[:,:455])

    def test_reader_budget(self):
        for base in retry.BASES:
            rec=retry.routine(base,2048)
            self.assertLess(rec['legal'],2048*2049//2)
            self.assertLessEqual(rec['legal'],rec['allocated'])
            self.assertLessEqual(rec['visited'],rec['rank_slots'])
        self.assertEqual(retry.extra('Ask',[{'target':90}]),dict(legal=366.,allocated=8192))

    def test_positions(self):
        m=retry.src.crossed.Reader('Dense')
        for a in retry.WINDOWS:
            offset,n=retry.WINDOWS[a]
            reader=retry.Reader(m,'Search',a,[{'target':100},{'target':212}])
            self.assertEqual(reader.positions.tolist(),[99+offset]*4+[211+offset]*4)
            self.assertEqual(reader.size,n)


if __name__=='__main__':
    unittest.main()
