"""F399. Known path and continuation fixtures, independent of GPU and study scores."""
import unittest
import numpy as np

import audit399
import ordercost_probe as p


class Checks(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(p.controls(), (8, 9))

    def test_permutation_and_repeats(self):
        rng = np.random.default_rng(9)
        ids = rng.integers(10000, size=(21, 288))
        ids[:, 96:112] = ids[:, 80:96]
        rank = rng.permuted(np.tile(np.arange(8), (21, 1)), axis=1)
        blocks = np.take_along_axis(ids[:, 80:208].reshape(21, 8, 16), rank[:, :, None], 1)
        choices = np.zeros((21, 6, 9), dtype='u1')
        choices[:, :, :8] = rng.permuted(np.tile(np.arange(8), (21, 6, 1)), axis=2)
        seq = {k: choices[:, j, :8] for k, j in p.COLUMNS.items()}
        expected, _ = audit399.reassemble(ids, dict(ids=blocks, rank=rank, choices=choices))
        histories = p.prepare(blocks, seq, rank)
        self.assertEqual(set(histories), set(expected))
        for k, v in histories.items():
            np.testing.assert_array_equal(v, expected[k])
        # A different truth label may only change the oracle prefixes.
        changed = p.prepare(blocks, seq, np.roll(rank, 1, axis=1))
        for k in set(histories)-{'True', 'Latest', 'TrueLast'}:
            np.testing.assert_array_equal(histories[k], changed[k])

    def test_earlier_contrast(self):
        rng = np.random.default_rng(4)
        rank = np.tile(np.arange(8), (220, 1))
        paths = {k: rank.copy() for k in p.COLUMNS}
        paths['Child'][110:] = rank[110:, ::-1]
        x = {k: np.full((220, 32), 3.) for k in p.prepare(np.zeros((220, 8, 16)), paths, rank)}
        x['True'] -= .08
        x['ChildLast'] -= .04
        x['Child'] -= .045
        x['Child'] += rng.normal(size=(220, 1))*.001
        report = p.summarize(x, rank, paths)
        self.assertEqual(report['decision'], 'success')
        self.assertEqual(report['earlier'], 'success')
        self.assertAlmostEqual(report['effects']['ChildEarlier']['mean'], .005, places=3)
        self.assertEqual(report['groups']['Child']['final']['n'], 110)
        self.assertEqual(report['groups']['Together']['wrongFinal'], {'n': 0})
        audit399.recount(report, x, paths)
        x['Child'] = x['ChildLast'].copy()
        report = p.summarize(x, rank, paths)
        self.assertEqual(report['decision'], 'success')
        self.assertEqual(report['earlier'], 'negative')

    def test_cost_recount(self):
        labels = np.arange(64).reshape(2, 32)
        z = np.zeros((2, 32, 10000), dtype='<u2')
        z[0, 0, 0] = 0x3f80  # BF16 1.0
        gold = np.zeros(labels.shape)
        gold[0, 0] = 1.
        norm = np.log(9999 + np.exp(gold))
        packet = dict(bits=(norm-gold)/np.log(2), sample=z, partition=norm, gold=gold)
        audit399.read_cost(packet, labels)
        with self.assertRaises(AssertionError):
            audit399.read_cost(packet, labels+1)

    def test_invalid_cost(self):
        rank = np.tile(np.arange(8), (8, 1))
        paths = {k: rank.copy() for k in p.COLUMNS}
        x = {k: np.ones((8, 32)) for k in p.prepare(np.zeros((8, 8, 16)), paths, rank)}
        x['True'][1, 0] = np.nan
        with self.assertRaises(AssertionError):
            p.summarize(x, rank, paths)


if __name__ == '__main__':
    unittest.main()
