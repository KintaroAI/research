"""CPU tests for the F148 measurements and fixed decision rule."""
import unittest
import numpy as np
import torch

from crossed import Reader
import rate_check as run
from rate_check_verify import decision, conclude


def case(losses, report=1., stopped=False):
    trace = [dict(step=n, bpb=v) for n, v in zip((0, 1200, 3000, 6000, 7700, 10000, 20000), losses)]
    record = dict(validation=trace)
    if stopped:
        record['stop'] = dict(step=8000)
    else:
        record['report'] = dict(bpb=report)
    return dict(**decision(record), report=record.get('report'))


class RateCheck(unittest.TestCase):
    def test_schedule(self):
        for name, peak in [('high', .0015), ('low', .0003)]:
            expected = np.array([peak*min(1, i/1000) for i in range(1, 20001)], dtype='f4')
            np.testing.assert_array_equal(run.schedule(name).numpy(), expected)

    def test_shifted(self):
        raw = np.arange(4*2048+1, dtype='u1')
        data = torch.tensor(raw).unfold(0, 2049, 2048).contiguous()
        ids = torch.tensor([[2, 0], [1, 3]])
        self.assertEqual(run.shift_errors(raw, data, ids), 0)
        data[3, -1] = 42
        self.assertEqual(run.shift_errors(raw, data, ids), 1)
        data[0, 100] = 42
        self.assertEqual(run.shift_errors(raw, data, ids), 3)

    @torch.no_grad()
    def test_qkv(self):
        model = Reader('Dense')
        for i, layer in enumerate(model.layers):
            w = layer.qkv.weight.view(256, 4, 3, 64)
            w.copy_(torch.tensor([i+1, -(i+2), i+3])[:, None])
        expected = torch.tensor([[1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 6]], dtype=torch.float)
        torch.testing.assert_close(run.weights(model), expected)

    def test_collapse(self):
        row = case([8, 2, 1.2, 1, .9, 1.4, .85])
        self.assertTrue(row['collapse'])
        self.assertEqual(row['first_collapse'], 10000)
        self.assertAlmostEqual(row['max_increase_after_milestone'], .5)
        self.assertFalse(row['usable'])
        self.assertTrue(case([8, 2, 1.1, 1, .9], stopped=True)['collapse'])
        self.assertIsNone(case([8, 3, 2, 3, 4, 5, 6])['collapse'])

    def test_margins(self):
        self.assertTrue(case([8, 2, 1.2, 1, 1.10, .9, .8])['usable'])
        self.assertFalse(case([8, 2, 1.2, 1, 1.11, .9, .8])['usable'])
        self.assertFalse(case([8, 2, 1.2, 1, 1, .9, .8], report=1.51)['usable'])
        self.assertFalse(case([8, 2, 1.7, 1.6, 1.6, 1.6, 1.51])['usable'])

    def test_decisions(self):
        ok = [8, 2, 1.2, 1, .9, .87, .8]
        failed = case([8, 2, 1.2, 1, .9, 2, 4], report=4)
        fits = dict(zip(run.ARMS, [failed, failed, case(ok), case(ok, report=1.05)]))
        self.assertTrue(conclude(fits)['trial'])
        self.assertTrue(conclude(fits)['rate_implicated'])
        fits['eager-high'] = case(ok)
        self.assertFalse(conclude(fits)['rate_implicated'])
        fits['graph-low'] = case(ok, report=1.06)
        self.assertFalse(conclude(fits)['trial'])
        fits['graph-low'] = case(ok[:4], stopped=True)
        self.assertFalse(conclude(fits)['trial'])
