import unittest

import torch

import channel_groups as g


class Controls(unittest.TestCase):
    def test_starts(self):
        for width in (1024, 2048):
            a, b = [g.starts(arm, width, torch.arange(16)[None]) for arm in g.ARMS]
            self.assertEqual(a['starts'], b['starts'])
            self.assertNotEqual(a['starts']['1461'], a['starts']['1462'])
            for rec in (a, b):
                self.assertLess(rec['ref']['error'], 1e-7)
                self.assertGreater(rec['ref']['wrong'], .001)
                self.assertEqual(rec['ref']['reach'], width//128)

    def test_bits(self):
        for arm in g.ARMS:
            for width, levels in ((1024, 3), (2048, 4)):
                m = g.Reader(arm, width)
                bits = [p.stages[0].bit for p in m.modules() if isinstance(p, g.Group)]
                self.assertEqual(bits, [(j if arm == 'Cycle256' else j//4) % levels for j in range(16)])
                if width == 1024:
                    total = sum(p.numel() for p in m.parameters())
                    self.assertEqual(total, g.audit.counts(width, 'Butterfly')['parameters'])

    def test_identity(self):
        with self.assertRaises(ValueError):
            g.Reader('Cycle', 1024)
        with self.assertRaises(ValueError):
            g.Reader('Layer256', 640)


if __name__ == '__main__':
    unittest.main()
