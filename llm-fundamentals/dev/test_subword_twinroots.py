"""CPU probes for F398."""
import unittest

import numpy as np
import torch

from audit381_paths import decisions
import subword_twinroots as test
import traverse_path as prior
import twinroots_path as twin


class Checks(unittest.TestCase):
    def test_swaps(self):
        rng = np.random.default_rng(0)
        data = rng.integers(256,size=(128,192),dtype='u1')
        changed = twin.swap(data)
        np.testing.assert_array_equal(data[:,96:],changed[:,:96])
        np.testing.assert_array_equal(twin.swap(changed),data)
        rng = np.random.default_rng(11)
        z = rng.normal(size=(128,8,7,2)).astype('f4')
        z[0,:,0] = 1
        flip = z[:,:,[0,2,1,5,6,3,4]].copy()
        flip[:,:,0] = flip[:,:,0,::-1].copy()
        a,b = [decisions(s,1)[0] for s in (z,flip)]
        self.assertEqual(test.symmetry(z,a,a,flip,b,b^4),8)
        b[2] ^= 4
        with self.assertRaises(AssertionError):
            test.symmetry(z,a,a,flip,b,b^4)

    def test_shared(self):
        torch.manual_seed(12)
        x = torch.randn(256,14,512)
        torch.manual_seed(3814)
        old = prior.Router((torch.zeros(4,512),torch.ones(4,512)))
        torch.manual_seed(3814)
        net = twin.Twin(twin.standardize(x))
        for a,b in ((old.query,net.query),(old.maps[1],net.maps[1]),(old.maps[2],net.maps[2])):
            for l,r in zip(a.parameters(),b.parameters(),strict=True):
                self.assertTrue(torch.equal(l,r))
        self.assertEqual(net.keys(x[0,:2],0).shape,(2,1,128))
        self.assertEqual(net.keys(x[0,:2],1).shape,(2,2,128))
        loss,*_ = net.objective(x[:64])
        loss.backward()
        for p in net.parameters():
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum()>0)
        score = twin.exhaustive(net,x)
        self.assertEqual(score.shape,(256,8,7,2))
        copies = x.clone()
        copies[:,[0,1]] = x[:,[1,0]]
        copies[:,2:6] = x[:,[4,5,2,3]]
        moved = twin.exhaustive(net,copies)
        torch.testing.assert_close(moved[:,:,0],score[:,:,0].flip(-1))
        torch.testing.assert_close(moved[:,:,1:],score[:,:,[2,1,5,6,3,4]])
        for width in (1,2):
            expected = decisions(score.numpy(),width)[0]
            np.testing.assert_array_equal(prior.replay(score,width).numpy(),expected)

    def test_ties(self):
        z = torch.zeros(20,8,7,2)
        for width in (1,2):
            self.assertTrue(prior.replay(z,width).eq(0).all())
            self.assertFalse(decisions(z.numpy(),width)[0].any())

    def test_thresholds(self):
        rows = dict(Hybrid=dict(joint=70,found=95),HybridOracle=dict(joint=100))
        intervals = dict(joint=[.02]*3,ids=[.02]*3,shuffled=[.3]*3,wrong=[.3]*3)
        training = dict(Hybrid=dict(reason='complete'),Shuffled=dict(reason='complete'))
        def run():
            return test.verdict(rows,100,intervals,training)['decision']
        self.assertEqual(run(),'success')
        for k in intervals:
            old = intervals[k][1]
            intervals[k][1] -= 1e-8
            self.assertEqual(run(),'negative')
            intervals[k][1] = old
        for k in ('joint','found'):
            rows['Hybrid'][k] -= 1
            self.assertEqual(run(),'negative')
            rows['Hybrid'][k] += 1
        training['Shuffled']['reason'] = 'timeout'
        self.assertEqual(run(),'inconclusive')
        bad = {'2000':.249,'4000':.249}
        self.assertTrue(test.stop(bad,4000,False))
        self.assertFalse(test.stop(bad,4000,True))
        self.assertFalse(test.stop(dict(bad,**{'4000':.25}),4000,False))

    def test_paired(self):
        values = np.arange(16)/16
        same = (values,values,values)
        items = dict(Hybrid=same,Three=same,Wrong=same,Shuffled=same)
        self.assertFalse(np.any(list(test.paired(items).values())))
        items['Hybrid'] = (values+.2,values+.4,values+.3)
        for k,v in test.paired(items).items():
            np.testing.assert_allclose(v,{'joint':.2,'ids':.4}.get(k,.3))


if __name__=='__main__':
    unittest.main()
