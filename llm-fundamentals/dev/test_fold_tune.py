"""Tests for continuation schedules, differentiable attention and dual Dense guardrails."""
from copy import deepcopy
import unittest

import numpy as np
import torch

import audit231
import fold_tune as study


def fake():
    def record(wins,bpb=0.75):
        return dict(text=dict(bpb=bpb),**{p:{g:dict(both=wins,median=1.)
            for g in study.GAPS} for p in study.PROBES})
    return {s:{'0':dict(Dense=record(100),Fold128=record(70)),
              '5000':dict(Dense=record(110),Fold128=record(88,.78))} for s in study.SEEDS}


class TestTune(unittest.TestCase):
    def test_differentiable_grouping(self):
        with study.front.readers():
            for w in (1,4):
                out,gradient = study.train.derivative(w,'cpu',length=1536)
                self.assertLess(max(out,*gradient),.05)

    def test_matching_forward_and_no_future_gradient(self):
        z = torch.randn(2,1536,1,3,64,requires_grad=True)
        with study.front.readers() as fold:
            for w in (1,4):
                y = study.train.attend(z,w)
                torch.testing.assert_close(y,fold.attend(z,w,'Fold128'),rtol=0,atol=1e-6)
                grad, = torch.autograd.grad(y[:,1300].sum(),z)
                self.assertEqual(torch.count_nonzero(grad[:,1301:]),0)
                self.assertGreater(float(grad[:,:128].abs().sum()),0)

    def test_rate_and_nonrepeating_schedules(self):
        schedules = list(map(study.train.schedule,study.SEEDS))
        for idx in schedules:
            self.assertEqual(len(set(idx)),10000)
            self.assertTrue(np.all((idx>=0)&(idx<200000)))
        self.assertFalse(np.array_equal(*schedules))
        rates = study.train.rates().numpy()
        np.testing.assert_allclose(rates[:100],np.arange(1,101)*3e-7)
        np.testing.assert_allclose(rates[100:],3e-5)

    def test_both_dense_controls_required(self):
        rows = fake()
        self.assertEqual(study.decide(rows)['decision'],'success')
        for s in rows:
            for k in ('0','5000'):
                for p in study.PROBES:
                    bad = deepcopy(rows)
                    bad[s][k]['Dense'][p]['far']['both']=111
                    self.assertEqual(study.decide(bad),audit231.decision(bad))
                    self.assertEqual(study.decide(bad)['decision'],'negative')
                bad = deepcopy(rows)
                bad[s][k]['Dense']['text']['bpb']=.749
                self.assertEqual(study.decide(bad)['decision'],'negative')
            bad = deepcopy(rows)
            bad[s]['5000']['Fold128']['scatter']['far']['median']=0
            self.assertEqual(study.decide(bad)['decision'],'negative')
        rows['1462']['5000']['Dense']['shift']['medium']['both']=79
        with self.assertRaises(AssertionError):
            study.decide(rows)

    def test_paired_interval_recount(self):
        rows=[dict(page=i%32+16,first=(i%32+16)*128+1) for i in range(256)]
        rng=np.random.default_rng(0)
        def example():
            return dict(text=dict(windows=rng.random(32)),
                        **{p:dict(scores=rng.random((256,2,2))) for p in study.PROBES})
        x,y=example(),example()
        draws=study.draws({k:(rows,None) for k in study.PROBES})
        data=study.comparison(x,y,draws)
        audit231.recount_changes(rows,x,y,data)
        data['scatter']['far']['won']+=1
        with self.assertRaises(AssertionError):
            audit231.recount_changes(rows,x,y,data)


if __name__=='__main__':
    unittest.main()
