import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

import map_residual as r


class TestDecision(unittest.TestCase):
    def test_involution(self):
        for p, expected in ((list(range(27)), False), ([0, 2, 1]+list(range(3, 27)), True),
                            ([1, 2, 0]+list(range(3, 27)), False)):
            self.assertEqual(r.candidate(dict(accepted=True, permutation=p)), expected)
            self.assertFalse(r.candidate(dict(accepted=False, permutation=p)))

    def test_support(self):
        x = np.full(256, 1.75)
        self.assertTrue(all(r.decide(True, x, x+.5, x)['choices'].values()))
        self.assertFalse(any(r.decide(False, x, x+.5, x)['choices'].values()))
        self.assertEqual(r.decide(True, x, x+.5, x+.2)['choices'],
                         dict(Stable=True, Gain=True, Residual=False, Fixed=False))

    def test_allowance(self):
        x = np.array([1., 3.]*128)
        yes = r.decide(True, x, x+.25, x+.09)
        self.assertTrue(yes['choices']['Residual'])
        self.assertFalse(yes['choices']['Fixed'])
        with self.assertRaises(AssertionError):
            r.decide(True, x, x.repeat(2), x)
        x[0] = np.inf
        with self.assertRaises(AssertionError):
            r.decide(True, x, x, x)

    def test_render(self):
        for key in (b'io', b'iors', b'rs', b'jq'):
            self.assertEqual(r.spell(r.spell(r.ALPHABET, key), key), r.ALPHABET)
        self.assertEqual(r.spell(b'ir os', b'iors'), b'os ir')

    def test_held_after_decision(self):
        choices = dict(a=True, b=False)
        base = np.full(352, 2.)
        row = r.grade(choices, base, base+1, base+.5)
        self.assertEqual(row['served'], dict(a=2.5, b=3.))
        self.assertFalse(row['sufficient'])
        self.assertTrue(row['useful'])

    def test_low_gain(self):
        x = np.full(256, 1.)
        self.assertEqual(r.decide(True, x, x+.02, x)['choices'],
                         dict(Stable=True, Gain=False, Residual=False, Fixed=False))

    def test_window(self):
        torch.manual_seed(10)
        net = r.Model(200, 0).eval()
        before = r.maps.bs.tensors_hash(net.named_parameters())
        data = torch.randint(97, 123, (768, 129))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'map.npz'
            rec, after = r.trial(net, data, np.ones(256), path)
            self.assertEqual(len(rec['lock']['readings']), 3)
            self.assertEqual(len(after[0]), 352)
            with np.load(path) as z:
                self.assertEqual(z['control'].shape, (2, 256))
                self.assertEqual(z['future'].shape, (2, 352))
                self.assertEqual(z['continuous'].size, 160*128)
        self.assertEqual(r.maps.bs.tensors_hash(net.named_parameters()), before)

    def test_missing_gain(self):
        def data():
            return dict(decision=dict(choices={k:False for k in r.POLICIES}), correct=False,
                        evaluation=dict(useful=False, sufficient=False, raw=1., mapped=1.))
        rec = [dict(order=o, cases={k:data() for k in r.CONDITIONS}) for o in r.ORDERS for _ in range(8)]
        for table in r.summarize(rec).values():
            self.assertTrue(table['inconclusive'])
            self.assertFalse(table['passed'])


if __name__ == '__main__':
    unittest.main()
