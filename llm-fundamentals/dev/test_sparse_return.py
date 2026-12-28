"""F139. Preserve optimizer identity and test the actual paid forecast path."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

import sparse_return as live
from wake_style import replay


class Returns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.nets = [live.job.te.Model(200, 0, s).eval() for s in (2702, 2703)]
        cls.row = torch.arange(129)%26+97

    def test_dispatch(self):
        raw = live.job.probe(self.nets, self.row[None])
        mix, agree, prefix = replay(raw)[:3, 0]
        before = [live.job.te.model_hash(m) for m in self.nets]
        for name, ref in zip(live.METHODS, (mix, prefix, agree)):
            costs, (count, d, keep) = live.forecast(self.nets, self.row, 1, 0., name)
            self.assertEqual(count, 2)
            self.assertEqual(d, ref['dual'])
            self.assertEqual(keep, 2 if d == 96 else ref['kept'])
            self.assertAlmostEqual(costs.mean(dtype=float)/live.LOG, ref['bpc'], places=5)
        self.assertEqual([live.job.te.model_hash(m) for m in self.nets], before)

    def test_no_hidden_second_call(self):
        with patch.object(self.nets[0].embed, 'forward', side_effect=AssertionError):
            costs, code = live.forecast(self.nets, self.row, 1, 100., 'Invite')
        self.assertEqual(code, (1, 0, 1))
        raw = live.job.probe(self.nets, self.row[None])
        np.testing.assert_allclose(costs, raw[0,32:,1], atol=3e-4, rtol=0)

    def test_ties_and_causality(self):
        same = [self.nets[0]]*2
        _, code = live.forecast(same, self.row, 1, 0., 'Prefix')
        self.assertEqual(code, (2, 0, 0))
        a, code = live.forecast(same, self.row, 0, 0., 'Invite')
        self.assertEqual(code, (2, 96, 2))
        changed = self.row.clone()
        changed[70:] = 33
        b, _ = live.forecast(same, changed, 0, 0., 'Invite')
        np.testing.assert_array_equal(a[:37], b[:37])

    def test_competition_and_restore(self):
        nets = [live.job.te.Model(200, 0, s) for s in (1, 2)]
        opts = [live.job.slow_optimizer(n) for n in nets]
        for i in (0, 1):
            live.job.step(([nets[i]], [opts[i]], [0]), self.row, 'Single', None, None)
        state = live.job.model_state(nets, opts, [1, 1])
        fp = live.fingerprint(state)
        restored = live.restore_pair(state, fp)
        _, k = live.job.step(restored, self.row, 'Winner', None, None)
        after = live.fingerprint(live.job.model_state(*restored))
        for key in fp:
            self.assertEqual(after[key][1-k], fp[key][1-k])
            self.assertNotEqual(after[key][k], fp[key][k])
        self.assertEqual(live.fingerprint(state), fp)

    def test_timed(self):
        a = live.indices(3, 74)
        self.assertEqual(a[-1], 74)
        np.testing.assert_array_equal(a[:8]//32, np.arange(2,10))
        np.testing.assert_array_equal(a[:8], live.indices(3, 85)[:8])
