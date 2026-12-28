"""Check online reentry, cache accounting and gradient isolation."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

import reopen as rr


class FakeCache:
    def __init__(self, net):
        self.end = 0
        self.logp = net

    def predict(self, ids):
        i = self.end
        self.end += len(ids)
        assert not i or len(ids) == 1
        return self.logp[i:self.end]


class Online(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.nets = [rr.sr.job.te.Model(200,0,s).eval() for s in (2702,2703)]
        cls.row = torch.arange(129)%26 + 97

    def test_cooldown_and_repeated_catchup(self):
        fake = [torch.tensor([[-12.,0.], [0.,-12.]])[k].repeat(128,1) for k in range(2)]
        with patch.object(rr.sr, 'Cache', FakeCache):
            losses, routes = rr.continuous(fake,torch.zeros(129,dtype=torch.long),0,
                                           np.full((2,2),-1.),False)
        np.testing.assert_array_equal(np.flatnonzero(routes==2),np.arange(0,96,17))
        self.assertTrue((routes[routes!=2]==1).all())
        np.testing.assert_allclose(losses[::17],np.log(2)-np.log1p(np.exp(-12)),atol=1e-6)

    def test_before_target(self):
        high = np.full((2,2),100.)
        high[:,1] = -1.
        row = self.row.clone()
        row[33:] = 44
        for test in (row,self.row):
            _,route = rr.continuous(self.nets,test,0,high,True)
            self.assertEqual(route[0],2)
        with patch.object(self.nets[1].embed,'forward',side_effect=AssertionError):
            _,route = rr.continuous(self.nets,self.row,0,high,False)
            self.assertTrue((route==0).all())

    def test_future_does_not_change_earlier_outputs(self):
        for mode in (False,True):
            cut = np.full((2,2),0.)
            row = self.row.clone()
            row[68:] = 42
            for a,b in zip(rr.continuous(self.nets,self.row,1,cut,mode),
                           rr.continuous(self.nets,row,1,cut,mode)):
                np.testing.assert_array_equal(a[:35],b[:35])

    def test_calibration(self):
        loss,h = np.random.default_rng(1).random((2,64,128,2))
        for method, limits in rr.calibrate(loss,h).items():
            hits = []
            for t in range(32,128):
                alarm = loss[:,t-32:t].mean(1)>limits[:,0]
                if method=='Confidence':
                    alarm |= h[:,t-15:t+1].mean(1)>limits[:,1]
                hits.append(alarm)
            np.testing.assert_array_equal(np.any(hits,axis=0).sum(0),[18,18])

    def test_observer_and_probe_preserve_learning(self):
        job = rr.sr.job
        nets = [job.te.Model(200,0,s) for s in (1,2)]
        opts = [job.slow_optimizer(n) for n in nets]
        for n,o in zip(nets,opts):
            job.step(([n],[o],[0]),self.row,'Single',None,None)
        saved = job.model_state(nets,opts,[1,1])
        a,b = (rr.sr.restore_pair(saved,rr.sr.fingerprint(saved)) for _ in range(2))
        observed = np.empty((128,2))
        handles = [n.register_forward_hook(rr.entropy_hook(observed,k)) for k,n in enumerate(a[0])]
        raw,h = rr.probe(a[0],self.row)
        costs, winner = job.step(a,self.row,'Winner',None,None)
        for handle in handles:
            handle.remove()
        other,w = job.step(b,self.row,'Winner',None,None)
        self.assertEqual(w,winner)
        self.assertEqual(rr.sr.fingerprint(job.model_state(*a)), rr.sr.fingerprint(job.model_state(*b)))
        np.testing.assert_array_equal(other,costs)
        np.testing.assert_array_equal(raw,costs)
        np.testing.assert_array_equal(observed,h)
        self.assertEqual(rr.sr.job.te.model_hash(a[0][1-w]),rr.sr.job.te.model_hash(nets[1-w]))

    def test_second_shared_positions(self):
        for cutoff,late,expected in [(0.,0.,32),(100.,0.,64),(100.,100.,128)]:
            rule = dict(busy=1,cutoff=cutoff,late_cutoff=late)
            _,route = rr.forecast([self.nets[0]]*2,self.row,rule,'Second')
            self.assertTrue((route[:expected-32]==1).all())
            self.assertTrue((route[expected-32:]==2).all())
