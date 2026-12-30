"""F440 CPU tests for the writer, controls, scoring and aggregation."""
import unittest

import numpy as np
import torch

import courier_model as net
import courier_score as score
from listener_score import design
from subword_model import Reader


class TestCourier(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)

    def test_score_and_bounds(self):
        score.decision_checks()
        self.assertEqual(score.both('inconclusive','success'),'inconclusive')
        self.assertEqual(score.both('success','success'),'success')

    def test_displacement(self):
        x = torch.arange(8*16).view(8,16)
        y = net.damage(x)
        self.assertTrue(torch.equal(x[:,13:],y[:,13:]))
        self.assertTrue(torch.equal(x[:4,:13],y[4:,:13]))
        self.assertTrue(torch.equal(x,net.damage(y)))

    def test_predictive_wire(self):
        reader = Reader(layers=2).requires_grad_(False)
        net_a = net.Heads(reader,True,net.Writer(reader,.005))
        x = torch.randint(0,10000,(8,24))
        w = net.source_wire('Joint',net_a,reader,x)
        other = x.clone()
        other[:,15:] = (x[:,15:]+1)%10000
        altered = net.source_wire('Joint',net_a,reader,other)
        self.assertEqual(w.element_size()*w.shape[-1],512)
        self.assertTrue(torch.equal(w[:,0],altered[:,0]))
        self.assertTrue(torch.equal(w[:,1],reader.table(x[:,15]).half()))
        objective = net.source_objective('Joint',reader)
        loss,forecast,reconstruction = objective(net_a,x)
        self.assertAlmostEqual(loss.item(),(forecast+.25*reconstruction).item())
        loss.backward()
        self.assertTrue(all(p.grad is not None and p.grad.norm()>0 for p in net_a.parameters()))
        self.assertTrue(all(p.grad is None for p in reader.parameters()))

    def test_position_change(self):
        reader = Reader(layers=2).requires_grad_(False)
        sender = net.Writer(reader,.01)
        x = torch.randint(0,10000,(12,15))
        a,b = x,x.flip(1)
        for method in ('MeanA','MeanB'):
            left,right = [net.body(method,reader,None,t) for t in (a,b)]
            torch.testing.assert_close(left,right)
        for method,model in [('Recent',None),('Joint',sender)]:
            left,right = [net.body(method,reader,model,t) for t in (a,b)]
            self.assertTrue(((left-right).norm(dim=1)>.00001).all())

    def test_panels(self):
        rng = np.random.default_rng(39)
        x = rng.integers(10,10000,(256,40))
        x[:,14:16] = np.arange(256)[:,None]//2
        x[:,16:24] = 0
        d = design(x[:,:16],x[:,16:24])
        d['held'] = x[:,:15]%2==0
        records = {}
        for arm in net.READERS:
            good = arm=='Joint'
            restore = x[:,:15].copy() if good else np.zeros_like(x[:,:15])
            v = records[arm] = dict(restore=restore)
            for kind in ('direct','ending','reverse'):
                cost = 1. if good and kind=='direct' else 2.
                v[kind+'_total'] = np.full((len(x),16),cost*np.log(2.))
                v[kind+'_chosen'] = np.zeros((len(x),16))
        result = score.summarize(records,x,d)
        self.assertEqual(result['Joint']['decision'],'success')
        self.assertEqual(result['Predict']['decision'],'negative')
        self.assertEqual(result['Joint']['effects']['neither']['mean'],1.)


if __name__=='__main__':
    unittest.main()
