"""F176 regression tests for the 256-bin first-layer cache."""
import unittest

import numpy as np
import torch

from search_layers import grouped, known, reference, group_prefix, result


class Grouped(unittest.TestCase):
    def test_exactness(self):
        err, effect = known('cpu')
        self.assertLess(err, 1e-4)
        self.assertGreater(effect, .1)

    def test_layout(self):
        torch.manual_seed(176)
        z = torch.randn(1024, 2, 3, 64)
        bins = torch.randint(256, (1024,))
        for t in (128, 256, 384, 1024):
            pred = grouped(z[:t], bins[:t])
            np.testing.assert_allclose(pred[-1, :64], reference(z, bins, t-1), atol=1e-5)
            _, counts = group_prefix(z[:t, :, 1:], bins[:t])
            self.assertEqual(int(counts[-1].sum()), max(t-256, 0))

    def test_ignores_suffix(self):
        torch.manual_seed(17)
        z = torch.randn(768, 2, 3, 64)
        bins = torch.randint(256, (768,))
        a = grouped(z, bins)
        z[591:] = 1
        bins[591:] = 0
        torch.testing.assert_close(grouped(z, bins)[:591], a[:591], atol=0, rtol=0)

    def test_decision(self):
        def row(loss):
            return dict(rows=[[loss, 0]]*16)
        arms = {m: row(1.) for m in ('Full', 'Full1', 'Full2', 'Full3', 'Full4', 'Position',
                                    'Mean+', 'Recent+', 'ByteRecent', 'Byte')}
        arms['Mean+'] = row(1.06)
        arms['Byte'] = row(.99)
        arms['Full1'] = row(.98)
        self.assertTrue(result(arms)['passed'])
        arms['ByteRecent'] = row(.992)
        self.assertTrue(result(arms)['repair'])
        self.assertFalse(result(arms)['passed'])


if __name__ == '__main__':
    unittest.main()
