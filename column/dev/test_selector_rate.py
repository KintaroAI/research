"""C118 fixtures. No fitting to archived boards or symbols."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import cue_endpoints as c
import selector_rate as r
import check_selector_rate as q


class RateTest(unittest.TestCase):
    def test_step_size(self):
        with tempfile.TemporaryDirectory() as folder:
            fits = r.fixture(Path(folder)/"synthetic")
            rate, count = r.first_ratio(fits)
            self.assertAlmostEqual(rate, .1, places=12)
            self.assertEqual(count, 50)
            self.assertAlmostEqual(q.paired(fits["Standard"][0], fits["Small"][0]), .1, places=12)
            for history, _, clocks, _ in fits.values():
                np.testing.assert_array_equal(clocks[48], [48, 0, 953])
                np.testing.assert_array_equal(clocks[49], [49, 1, 1920])
                self.assertEqual(r.t.movement(history)[0].sum(), 1)
            fits["Small"][0]["router.cue.start"][49, 0] += .01
            with self.assertRaises(AssertionError):
                q.paired(fits["Standard"][0], fits["Small"][0])

    def test_independent_route_scoring(self):
        rng = np.random.default_rng(900)
        tiles = rng.standard_normal(size=(5, 2, 4, 16, 16))
        model = c.CueReader(55).double()
        for key in [11601, 11602]:
            a, b, c0 = r.read(model, torch.tensor(tiles), key)
            x, y, z = q.inspect(key, tiles.transpose(1, 0, 2, 3, 4), r.p.weights(model))
            np.testing.assert_array_equal(a, x)
            np.testing.assert_array_equal(b, y)
            self.assertAlmostEqual(c0, z, places=11)

    def test_ties_and_wrong_tiles(self):
        key = 11601
        scores = torch.zeros(7, 2, 4, 4, dtype=torch.double)
        scores[:, :, np.arange(4), np.argsort(c.KEY[key-200])] = 3
        self.assertEqual(r.read(lambda _: scores, None, key)[2], 3)
        scores[0, 0, 0, 0] = 3
        self.assertEqual(r.read(lambda _: scores, None, key)[2], 0)
        scores[0, 0, 0, 0] = 5
        self.assertEqual(r.read(lambda _: scores, None, key)[2], -2)

    def test_rate_identifiers(self):
        self.assertEqual(r.RATES, {"Standard": .005, "Small": .0005})
        self.assertEqual(r.PILOT, q.FIRST_LOSS)


if __name__ == "__main__":
    unittest.main()
