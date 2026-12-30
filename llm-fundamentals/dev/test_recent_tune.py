"""F238. Direct gradients, layer identity, causality and final decision boundaries."""
from copy import deepcopy
import unittest

import torch

import audit238
import recent_tune as study
from story_normalized import Reader


def fake():
    def entry(n,x=.75):
        return dict(text=dict(bpb=x),**{p:{g:dict(both=n,median=2.) for g in study.GAPS}
                                        for p in study.PROBES})
    results,controls,changes = {},{},{}
    for s in study.SEEDS:
        results[s] = {'0':dict(Recent=entry(85,.77),FullLast=entry(115)),
                      '5000':dict(Recent=entry(88),FullLast=entry(120))}
        controls[s] = {'0':dict(Dense=entry(105)),'5000':dict(Dense=entry(110))}
        changes[s] = dict(start=dict(text=dict(diff=-.02,ci=[-.03,-.01])))
    return results,controls,changes


class TestRecentTune(unittest.TestCase):
    def test_derivatives_at_both_window_sizes(self):
        for w in (1,4):
            error,grad = study.derivative(w,'cpu',1536)
            self.assertLess(max(error,*grad),.05)

    def test_diagnostic_only_replaces_fourth_layer(self):
        m = Reader('Dense')
        x = torch.arange(1536)[None,:]%256
        study.install(m,'Recent')
        original = [b.forward.__func__ for b in m.layers]
        a = m(x)
        study.install(m,'FullLast')
        changed = [b.forward.__func__ for b in m.layers]
        self.assertEqual(original[:3],changed[:3])
        self.assertIs(changed[3],study.crossed.Layer.forward)
        self.assertIsNot(original[3],changed[3])
        self.assertLess(max(study.direct_last(m,x)),.001)
        b = m(x)
        torch.testing.assert_close(a[:,:640],b[:,:640],rtol=1e-4,atol=1e-4)
        self.assertGreater(float((a-b).detach().abs().max()),.001)
        study.install(m,'Recent')
        torch.testing.assert_close(a,m(x),rtol=0,atol=0)

    def test_current_and_future_gradients(self):
        z = torch.randn(1,1536,1,3,64,requires_grad=True)
        y = study.tree.attend(z,1,'Recent')
        g, = torch.autograd.grad(y[:,1301].sum(),z)
        self.assertEqual(torch.count_nonzero(g[:,1302:]),0)
        self.assertGreater(float(g[:,:128].abs().sum()),0.)

    def test_full_last_cannot_rescue_any_miss(self):
        results,controls,changes = fake()
        self.assertEqual(study.decide(results,controls,changes)['decision'],'success')
        for s in study.SEEDS:
            for p in study.PROBES:
                for g in study.GAPS:
                    bad = deepcopy(results)
                    bad[s]['5000']['Recent'][p][g]['both']=87
                    outcome = study.decide(bad,controls,changes)
                    self.assertEqual(outcome,audit238.decision(bad,controls,changes))
                    self.assertEqual(outcome['decision'],'negative')
        changes['1462']['start']['text']['ci'][1]=0
        self.assertEqual(study.decide(results,controls,changes)['decision'],'negative')

    def test_frozen_dense_and_absolute_loss_checks(self):
        results,controls,changes = fake()
        controls['1461']['0']['Dense']['shift']['far']['both']=111
        self.assertEqual(study.decide(results,controls,changes)['decision'],'negative')
        results,controls,changes = fake()
        controls['1462']['0']['Dense']['text']['bpb']=.719
        self.assertEqual(study.decide(results,controls,changes)['decision'],'negative')
        results,controls,changes = fake()
        results['1461']['5000']['Recent']['text']['bpb']=.767
        changes['1461']['start']['text']['diff']=-.003
        outcome = study.decide(results,controls,changes)
        self.assertEqual(outcome,audit238.decision(results,controls,changes))
        self.assertEqual(outcome['decision'],'negative')


if __name__=='__main__':
    unittest.main()
