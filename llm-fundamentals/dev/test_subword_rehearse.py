"""F453. Synthetic probes for masking, scoring and matched work."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

from audit453 import verify_report
import rehearse_fit as fit
import rehearse_score as score
import listener_adapter as bridge


class TestPractice(unittest.TestCase):
    def test_counts(self):
        turns = [fit.rotate(i) for i in range(64)]
        for j in range(4):
            for k in score.PRACTICE:
                self.assertEqual(sum(t[j]==k for t in turns),16)
        masks = {k:fit.each_mask(k,256,'cpu').sum(0).tolist() for k in score.PRACTICE}
        self.assertEqual(masks,dict(One=[256,0,0],Two=[0,256,0],Four=[0,0,256],Blend=[128,0,128]))

    def test_gradients(self):
        torch.manual_seed(0)
        x = torch.randn(256,4,2,256,requires_grad=True)
        labels = torch.randint(0,11,(256,8))
        ids = torch.arange(256)
        reader = SimpleNamespace(table=nn.Embedding(11,256),read=nn.Linear(256,11),
                                 hidden=lambda v:v.cumsum(1))
        adapter = bridge.Bridge(.1)
        for k in score.PRACTICE:
            losses = fit.objective(reader,x,labels,k)(adapter,ids)
            grad, = torch.autograd.grad(losses[0],x)
            acts = (grad.abs().sum((2,3))>0).sum(1)
            wanted = [1,4]*128 if k=='Blend' else [dict(One=1,Two=2,Four=4)[k]]*256
            self.assertEqual(acts.tolist(),wanted)
            if k!='Blend':
                torch.testing.assert_close(losses[0],losses[1+['One','Two','Four'].index(k)])

    def test_decisions(self):
        score.checks()
        def value(v):
            return np.full((32,16),float(v))
        costs = {'Raw'+str(n):value(3) for n in (2,8,16,22,32,64)}
        costs['Raw64'] = value(2)
        for w in score.WRITERS:
            for p in ('',*score.PRACTICE):
                for s in score.LAYOUTS:
                    costs[w+p+s] = value(3)
        costs['JointBlend4'] = value(2.3)
        costs['JointBlend1'] = value(2.9)
        costs['MeanBTwo4'] = value(2.5)
        costs['RecentOneMixed'] = value(2.7)
        early = np.broadcast_to(np.arange(8)<4,(32,8))
        r = score.evaluate(costs,dict(early=early,new=~early))
        self.assertEqual(r['joint']['JointBlend'],'success')
        self.assertEqual(r['transfer']['MeanBTwo'],'success')
        self.assertEqual(r['mixed']['RecentOne'],'success')
        self.assertEqual(r['four']['PredictFour'],'negative')
        verify_report(costs,r,early,~early)

    def test_pilot_stop(self):
        stats = {'Blend':{'1':dict(bits=2.,saving=.02),'4':dict(bits=3.,saving=.019)}}
        self.assertFalse(fit.passed(stats))
        stats['Blend']['4']['saving'] = .02
        self.assertTrue(fit.passed(stats))


if __name__=='__main__':
    unittest.main()
