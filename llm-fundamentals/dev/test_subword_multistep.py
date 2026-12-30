"""F335. CPU loss layout, stop-gradient, sampling and nested outcome controls."""
import unittest

import numpy as np
import torch
from torch.nn import functional as F

import audit335
import subword_multistep as task


class MultiTests(unittest.TestCase):
    def test_rows(self):
        torch.manual_seed(7)
        # Different values and a strong directional difference between siblings.
        clean = [torch.randn(8*(32>>k),2,7) for k in range(6)]
        def expand(x,d):
            return torch.stack((x+d*.02,x.flip(-1)-d*.03),dim=1).reshape(-1,2,7)
        leaves,paths = task.errors(clean,expand)
        actual = []
        expected = {}
        for start in range(6):
            take = slice(2*start,2*start+2) if start<4 else slice(None)
            select = lambda x:x.reshape(8,-1,2,7)[take].reshape(-1,2,7)
            x = select(clean[start])
            for j in reversed(range(start)):
                x = expand(x,j+1)
                expected[start,j] = 1-F.cosine_similarity(x,select(clean[j]),dim=-1).mean()
            actual.append(x)
        assert len(expected)==15
        torch.testing.assert_close(leaves,torch.cat(actual))
        torch.testing.assert_close(paths,expected)

    def test_detach(self):
        x = torch.tensor([[1.,2.,5.]],requires_grad=True)
        t = torch.tensor([[5.,-2.,0.]],requires_grad=True)
        task.residual(x,t).backward()
        self.assertIsNone(t.grad)
        self.assertGreater(x.grad.abs().sum().item(),0)
        self.assertAlmostEqual(task.residual(x.detach(),x.detach()).item(),0.,delta=2e-7)

    def test_coefficients(self):
        ce = torch.rand(6,requires_grad=True)
        entries = {(i,j):torch.rand((),requires_grad=True) for i in range(1,6) for j in range(i)}
        aux = task.distances(entries)
        torch.testing.assert_close(task.loss(ce,aux,0.),ce.mean()+.5*aux[0])
        task.loss(ce,aux).backward()
        torch.testing.assert_close(ce.grad,torch.full((6,),1/6))
        for (d,j),term in entries.items():
            self.assertAlmostEqual(term.grad.item(),.05 if d==j+1 else .025)

    def test_audit(self):
        rng = np.random.default_rng(335)
        log = rng.random((100,13))
        log[:,0] = log[:,2:8].mean(1)+.25*log[:,8]+log[:,9:]@np.arange(4,0,-1)/40
        audit335.loss_check(log)
        log[:,0] += .001
        with self.assertRaises(AssertionError):
            audit335.loss_check(log)

    def test_nested(self):
        x = np.tile(np.arange(256),(8,1))
        a = np.tile(x,(6,1,1))
        b = a.copy()
        b[4,0,:3] += 1
        vals = task.differences(x,a,b)
        self.assertEqual(vals['exact128']['estimate'],-1/16)
        self.assertEqual(vals['token128']['estimate'],-3/2048)
        self.assertEqual(vals['whole128']['estimate'],-1/8)
        audit335.contrasts(a,b,x,vals)
        vals['whole128']['ci95'][1] = 1.
        with self.assertRaises(AssertionError):
            audit335.contrasts(a,b,x,vals)

    def test_control(self):
        arm = lambda:dict(levels=[dict(clean=dict(acc=.50)) for _ in range(6)])
        r = dict(training={k:dict(reason='complete',steps=60000) for k in ('Plain','Random')},
                 decision='negative',arms=dict(Plain=arm(),Random=arm()))
        self.assertEqual(task.reference(r),'Plain')
        r['arms']['Random']['levels'][5]['clean']['acc'] = .505
        self.assertEqual(task.reference(r),'Random')
        r['training']['Plain']['steps'] = 59999
        with self.assertRaises(AssertionError):
            task.reference(r)


if __name__=='__main__':
    unittest.main()
