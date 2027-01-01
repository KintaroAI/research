"""F619 regressions exercise both untrained and nonzero shared operations."""
import unittest
import numpy as np
import torch
from torch.nn import functional as F

from .routing import Merger, ARMS, search, SEED
from .route_check import fixtures
from .route_learn import objectives, TEMP, partition
from .verify_route import descend, READS


class RouteTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(SEED)
        self.rng = np.random.default_rng(SEED)

    def test_boundaries_and_plant(self):
        for arm in ARMS:
            passed, cases = fixtures(arm)
            self.assertEqual(passed,3)
            self.assertTrue(all(cases))

    def test_manual_target(self):
        # Two queries whose hard and highest-scoring target disagree.
        x = torch.eye(8)
        pos = torch.tensor([3,7])
        q = torch.tensor([[.1,.2,.05,.15,.1,.05,.1,.1],[.1,.1,.1,.1,.18,.15,.1,.1]])
        one = torch.eye(8)[::2]
        for slots in (1,2):
            loss = objectives([one], q, pos, q@x.T, slots)[0]
            scores = (q[:,::2].reshape(2,-1,slots).amax(2)/TEMP).log_softmax(1)
            weights = (q.reshape(2,-1,slots*2).amax(2)/TEMP).softmax(1)
            self.assertAlmostEqual(float(loss[0]),float(-scores[range(2),pos//(slots*2)].mean()),6)
            self.assertAlmostEqual(float(loss[1]),float(-(scores*weights).sum()/2),6)

    def test_no_cross_node_information(self):
        x = F.normalize(torch.randn(32,768))
        for arm in ARMS[1:]:
            net = Merger(arm).eval()
            for p in net.parameters():
                torch.nn.init.normal_(p,std=.035)
            base = net.stack(x,3)
            for i in (1,2,3):
                n = 2**i*net.slots
                altered = x.clone()
                altered[n:] = altered[n:].flip(0)
                actual = net.stack(altered,i)[-1]
                torch.testing.assert_close(base[i-1][:net.slots],actual[:net.slots])
            self.assertTrue(all(torch.isfinite(y).all() for y in base))

    def test_stream_coverage(self):
        x = F.normalize(torch.randn(1080,768)).numpy()
        pos = np.arange(3113)%len(x)
        groups = partition(x,pos,self.rng)
        np.testing.assert_array_equal(np.sort(np.concatenate([g.rows for g in groups])),np.arange(len(pos)))
        for a in groups:
            np.testing.assert_array_equal(a.ids[a.pos],pos[a.rows])

    def test_nonzero_models(self):
        for arm in ARMS[1:]:
            net = Merger(arm).eval()
            for p in net.parameters():
                torch.nn.init.normal_(p,std=.04)
            for n in (3,17,251,261,270,513):
                x = F.normalize(torch.randn(n,768)).numpy()
                owners = np.arange(n)
                order = self.rng.permutation(n)
                vectors = net.encode(x[order])
                first = [np.minimum.reduceat(order,np.arange(0,n,w*net.slots)) for w in (2,4,8)]
                for q in x[:2]:
                    got = search(x,order,owners,vectors,first,q,4,net.slots)
                    visits, reads = descend(order.tolist(),vectors,q,net.slots)
                    seen = visits[-1]
                    dots = np.einsum('ij,j->i',x,q,dtype=np.float64)
                    expected = sorted(seen,key=lambda j:(-dots[j],j))[:4]
                    self.assertEqual(got["ranking"],expected)
                    self.assertEqual(got["reads"],sum(reads[k] for k in READS))


if __name__ == "__main__":
    unittest.main()
