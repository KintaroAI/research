"""C120 timing and candidate tests with artificial evidence only."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import check_selector_online as audit
import selector_online as x


class SingleAnswerTests(unittest.TestCase):
    def test_visible_forecasts(self):
        n = 10
        rng = np.random.default_rng(79001)
        assignment = rng.integers(16, size=(n, 2))
        old_pairs = x.c.ORDERS[rng.integers(12, size=(n, 2))]
        labels = x.truths(assignment, old_pairs)
        self.assertEqual(labels.shape, (n, 24))
        diff = np.empty((n, 2, 6), dtype=int)
        for i, (a, b) in enumerate(x.p.PAIRS):
            diff[:, :, i] = (assignment >> a ^ assignment >> b) & 1
        grid = 1+diff[:, 0, :, None]-diff[:, 1, None, :]
        np.testing.assert_array_equal(x.forecasts(grid, old_pairs), labels)
        goals = x.truths(assignment[:, ::-1], old_pairs[:, ::-1])
        np.testing.assert_array_equal(goals, 2-labels)

    def test_shapes_and_held(self):
        n = 3
        rng = np.random.default_rng(79002)
        upper = x.r.known_upper()
        net = x.p.Network("Contrast", 79003).double()
        router = x.c.CueReader(79004).double()
        data = x.visual(net, upper, router, rng.normal(size=(n, 2, 40, 40)),
                        rng.normal(size=(n, 2, 2, 16, 16)), 11601)
        self.assertEqual(data["marker_reading"].shape, (n, 2, 4, 4))
        self.assertEqual(data["candidates"].shape, (n, 24))
        for role in range(2):
            score = audit.q.pairs(data["scores"][:, role])
            order = np.asarray(audit.c.ROUTES)[score.argmax(-1)]
            np.testing.assert_array_equal(order, data["picked"][:, role])
        row = torch.tensor(data["messages"])
        with torch.no_grad():
            generic = x.r.upper_logits(upper, row[:, :, None, :].repeat(1, 1, 16, 1))
            np.testing.assert_array_equal(data["classes"], generic[:, 0].argmax(-1).numpy())

    def test_identification_fixture(self):
        v = x.p.TRUTH
        compare = v[:, x.CANONICAL[:, 0]] ^ v[:, x.CANONICAL[:, 1]]
        truth = (1+compare[:, None, :, None]-compare[None, :, None, :]).reshape(1, 256, 6, 6)
        exact = np.tile(truth, (24, 1, 1, 1))
        total, counts = x.overlap(exact, exact)
        self.assertEqual(total, 3538944)
        self.assertEqual(counts.size, 158976)
        self.assertEqual(set(np.unique(counts)), {96, 128})
        with tempfile.TemporaryDirectory() as dest:
            states = x.qualification(truth, Path(dest))
        delayed = states["change_Wait"]
        self.assertTrue((delayed["active"][:4]==0).all())
        self.assertNotEqual(delayed["prediction"][3], delayed["labels"][3])
        self.assertEqual(delayed["active"][-1], x.SWAP)
        self.assertEqual((states["change_Fixed"]["prediction"] != delayed["labels"]).sum(), 128)
        held = dict(answers=exact, swapped=2-exact)
        for k in range(24):
            record = x.held_scores(held, k, k)
            self.assertEqual(record["answers_withheld"], 73728)
            self.assertEqual(record["swapped_practiced"], 147456)

    def test_no_retroactive_credit(self):
        predicted = np.zeros((4, 24), dtype=int)
        predicted[1, [3, 4]] = 2
        predicted[2, 3] = predicted[3, 3] = 2
        actual = np.array([0, 2, 2, 2])
        state = x.replay("Wait", predicted, x.observations(actual, "Wait", 2))
        np.testing.assert_array_equal(state["active"], [0, 0, 0, 3, 3])
        np.testing.assert_array_equal(state["prediction"], [0, 0, 0, 2])
        result = x.describe(state, predicted, actual, 3, 2)
        self.assertEqual(result["identified"], 2)
        self.assertEqual(result["installed"], 2)
        self.assertEqual(result["first48"]["errors"], 2)
        self.assertEqual(result["first48"]["possible"], 1)

    def test_unanimous_mistake(self):
        predicted = np.zeros((3, 24), dtype=int)
        predicted[0, [1, 2]] = 1
        predicted[1, [1, 2]] = 2
        predicted[2, [1, 2]] = [2, 1]
        actual = np.array([1, 2, 1])
        wait = x.replay("Wait", predicted, x.observations(actual, "Wait", 1))
        result = x.describe(wait, predicted, actual, 2, 1)
        self.assertEqual(result["first48"], dict(trigger=1, consensus=1, excluded=1, possible=0, errors=3))
        eager = x.replay("Eager", predicted, x.observations(actual, "Eager", 1))
        self.assertEqual(eager["prediction"][1], 2)

    def test_alarm_only_for_timed(self):
        wave = np.ones((5, 24), dtype=int)
        wave[0, 1:22] = 2
        wave[1, 1:23] = 2
        wave[2:, 1:] = 0
        actual = wave[:, 23]
        first = x.replay("Wait", wave, x.observations(actual, "Wait", 1))
        other = x.replay("Wait", wave, x.observations(actual, "Wait", 4))
        alarm = x.replay("Timed", wave, x.observations(actual, "Timed", 1))
        for k in first:
            np.testing.assert_array_equal(first[k], other[k])
        self.assertEqual(first["live"][-1].sum(), 23)
        self.assertEqual(alarm["live"][-1].sum(), 1)
        self.assertEqual(alarm["active"][-1], 23)

    def test_compatible_history_audit(self):
        rng = np.random.default_rng(99001)
        output = rng.integers(0, 3, (72, 24))
        output[:7] = 1
        for idx in (0, 5, 20, 23):
            actual = output[:, idx].copy()
            actual[:4] = output[:4, 0]
            for arm in x.ARMS:
                view = x.replay(arm, output, x.observations(actual, arm, 5))
                stats = x.describe(view, output, actual, idx, 5)
                live, active = audit.replay(view, output, actual, arm, 5)
                audit.check_summary(dict(stats, key=idx, onset=5), output, actual, active, live)


if __name__ == "__main__":
    unittest.main()
