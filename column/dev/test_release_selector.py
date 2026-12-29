"""C117 synthetic checks. No C116 weights, scene archives or study streams."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

import check_release_selector as q
import cue_endpoints as c
import release_selector as r


class TestRelease(unittest.TestCase):
    def test_optimizer_boundary(self):
        with TemporaryDirectory() as temp:
            dest = Path(temp)/"artificial"
            result = dict((arm, (clock.tolist(), changed)) for arm, clock, changed in r.fixture(dest))
            self.assertEqual(result["Frozen"], ([49, 0, 953], 0))
            self.assertEqual(result["Immediate"], ([49, 49, 1920], 49))
            self.assertEqual(result["Delayed"], ([49, 1, 1920], 1))
            delayed = q.load(dest/"Delayed_history.npz")
            q.frozen_prefix(dest, delayed)
            q.verify_clock(dest, "Delayed", delayed)
            logs = np.load(dest/"Delayed_clocks.npy")
            logs[-1, 0] = 1
            np.save(dest/"Delayed_clocks.npy", logs)
            with self.assertRaises(AssertionError):
                q.verify_clock(dest, "Delayed", delayed)

    def test_fresh_uses_original_symbols(self):
        for new, prior in ((11701, 11601), (11702, 11602)):
            self.assertEqual(r.origin(new), prior)
            self.assertEqual(r.origin(prior), prior)

    def test_tile_cache(self):
        rng = np.random.default_rng(301)
        tiles = rng.normal(size=(8, 2, 4, 16, 16))
        selector = c.CueReader(5).double()
        for seed in c.KEY:
            pairs = np.array(c.KEY[seed])[c.ORDERS[::2]]
            inputs = np.stack([c.requests(tiles[:, side], seed)[:, ::2] for side in range(2)], 1)
            frozen = selector(torch.tensor(tiles))[:, :, pairs]
            paired = selector(torch.tensor(inputs))
            torch.testing.assert_close(frozen, paired)

    def test_transient_failure_and_threshold(self):
        key = 11601
        addresses = np.tile(np.argsort(c.KEY[key-200]), (241, 24, 2, 1))
        routes = np.tile(np.arange(0, 12, 2), (241, 24, 2, 1))
        history = {"router.a": np.arange(241).reshape(-1, 1)}
        steps = {240: dict(addresses=[96, 96], ordered=[144, 144], passes=True)}

        def record():
            return r.describe(key, history, np.zeros((240, 7)), np.zeros((241, 3)), addresses, routes, steps)
        self.assertTrue(record()["retained"])
        routes[49, 0, 0, 0] = 1  # 143/144 is enough
        self.assertTrue(record()["retained"])
        addresses[50, 0, 0, 0] += 1  # 95/96 is insufficient
        self.assertFalse(record()["retained"])
        self.assertEqual(record()["first_loss"], 50)
        self.assertIsNone(record()["first_collapse"])
        routes[60, ...] = 2
        self.assertEqual(record()["first_collapse"], 60)
        self.assertFalse(record()["final_loss"])

    def test_no_rescue_without_failure(self):
        rows = {s: {"Frozen": {"steps": {240: {"passes": True}}},
                    "Immediate": {"final_loss": False}, "Delayed": {"retained": True}} for s in r.SEEDS}
        self.assertFalse(r.decisions(rows)["fresh"]["rescue"])
        rows[11601]["Immediate"]["final_loss"] = True
        self.assertTrue(r.decisions(rows)["known"]["rescue"])
        self.assertFalse(r.decisions(rows)["fresh"]["rescue"])
        rows[11702]["Immediate"]["final_loss"] = True
        self.assertTrue(r.decisions(rows)["fresh"]["rescue"])
        rows[11701]["Delayed"]["retained"] = False
        self.assertFalse(r.decisions(rows)["fresh"]["rescue"])


if __name__ == "__main__":
    unittest.main()
