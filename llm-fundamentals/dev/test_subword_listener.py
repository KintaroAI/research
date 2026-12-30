"""F418. CPU checks of the adapter, causal shift, exchanges and scoring."""
import unittest

import numpy as np
import torch

import listener_adapter as bridge
import listener_score as metrics
from subword_model import Reader


def model():
    torch.manual_seed(1)
    return Reader(layers=1).eval().requires_grad_(False)


class TestBridge(unittest.TestCase):
    def test_timing(self):
        lm = model()
        x = torch.arange(2*16).view(2, 16)
        y = torch.arange(48).view(2, 24)
        forecast = bridge.predict(lm, lm.table(x), y, True)
        logits = lm(torch.cat([x,y[:, :-1]], 1))
        expected = torch.cat([logits[:, 15:23], logits[:, 31:39]], 1)
        torch.testing.assert_close(forecast, expected)
        changed = y.clone()
        changed[:, 8:] += 50
        other = bridge.predict(lm, lm.table(x), changed, True)
        torch.testing.assert_close(forecast[:, :8], other[:, :8])
        self.assertFalse(torch.equal(forecast[:, 8:], other[:, 8:]))

    def test_freeze(self):
        lm = model()
        x, y = torch.randint(100, (4,16)), torch.randint(100, (4,8))
        a, b = bridge.fresh(lm), bridge.fresh(lm)
        self.assertEqual(bridge.state(a), bridge.state(b))
        v = a(bridge.simple('Pool', lm, x).half())
        torch.testing.assert_close(v.norm(dim=2), torch.full((4,2),a.length))
        bridge.predict(lm, v, y).mean().backward()
        self.assertTrue(all(w.grad is None for w in lm.parameters()))
        self.assertGreater(float(a.net[1].weight.grad.norm()), 0.)

    def test_simple(self):
        lm = model()
        x = torch.arange(64).view(4,16)
        torch.testing.assert_close(bridge.simple('Last', lm, x), lm.table(x[:,14:]))
        torch.testing.assert_close(bridge.simple('Blank', lm, x),
                                   bridge.simple('Blank', lm, x+222))
        v = bridge.simple('Pool', lm, x)
        torch.testing.assert_close(v[:, 0], lm.table(x[:, :15]).mean(1))
        torch.testing.assert_close(v[:, 1], lm.table(x[:, -1]))

    def test_donor(self):
        x = np.array([[3,1,2],[4,7,9],[9,1,2],[6,1,2],[8,3,7],[7,7,9]])
        y = np.array([[6,3,9]]*6)
        z = metrics.design(x,y)
        np.testing.assert_array_equal(z['ending'], [3,5,0,2,4,1])
        np.testing.assert_array_equal(z['neither'][0], [False, False, True])
        self.assertFalse(z['neither'][4].any())
        np.testing.assert_array_equal(z['strict'], [False,False,False,False,False,False])

    def test_resample(self):
        # Group counts differ. Weight IDs equally and resample whole groups.
        y = np.array([1.,1.,0.,0.,0.,0.])
        d = metrics.bootstrap({'a':(y,np.ones(6))},4183,np.array([0,0,1,1,1,1]))
        self.assertAlmostEqual(d['a']['mean'],1/3)
        self.assertEqual(d['a']['ci95'],[0.,1.])

    def test_cuts(self):
        a = {k:dict(mean=.02, ci95=[.001,.04]) for k in
             ('Copy','Shift','Blank','Tail','Pool','Last','ending','strict','neither')}
        self.assertEqual(metrics.verdict(a, True), 'success')
        a['Tail']['mean'] = 0.
        self.assertEqual(metrics.verdict(a, True), 'negative')
        self.assertEqual(metrics.verdict(a), 'success')
        a['strict']['ci95'][0] = 0.
        self.assertEqual(metrics.verdict(a), 'inconclusive')
        a['ending']['mean'] = .01999
        self.assertEqual(metrics.verdict(a), 'negative')


if __name__ == '__main__':
    unittest.main()
