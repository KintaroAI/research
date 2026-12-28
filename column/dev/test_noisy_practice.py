import copy
from itertools import product
import unittest

import check_noisy_practice as auditor
import noisy_practice as c


class PracticeTest(unittest.TestCase):
    def test_only_129_through_384(self):
        layout = c.c61.c34.setup(6301)["layout"]
        original = list(c.c61.observed(6301, layout, False, 2))
        extended = list(c.c61.observed(6301, layout, False, 2, through=384))
        self.assertEqual(original[:128], extended[:128])
        self.assertEqual(original[384:], extended[384:])
        self.assertNotEqual(original[128:384], extended[128:384])
        for (x, y), (a, b) in zip(original[128:384], extended[128:384], strict=True):
            self.assertEqual(y, b)
            for role, position in enumerate(layout):
                if x[position] != a[position]:
                    self.assertIn(role, range(0, 16, 2))
                    self.assertEqual(a[position], a[layout[role ^ 8]])

    def test_independent_mask_rejects_short(self):
        layout = c.c61.c34.setup(6302)["layout"]
        rows = c.base.encode(c.c61.observed(6302, layout, True, 2, through=384))
        auditor.audit61.check_sensor("6302", layout, True, 2, rows, through=384)
        with self.assertRaises(AssertionError):
            auditor.audit61.check_sensor("6302", layout, True, 2, rows)

    def test_identity_and_copy_classification(self):
        layout = c.c61.c34.setup(6301)["layout"]
        for j, pair in product(range(8), c.base.PAIRS):
            state = [c.base.INDEX[pair], "0001", False, 0]
            self.assertEqual(c.kind(state, j, layout, False), auditor.classify(state, j, layout, False))
            self.assertIsNone(c.kind(state, j, layout, True))
            self.assertEqual(c.kind([state[0], "...1"], j, layout, False), "other")

    def test_matched_history_and_wiring(self):
        config = c.c61.c34.setup(6302)
        def one(duration):
            rows = list(c.c61.observed(6302, config["layout"], False, 2, through=duration))[:136]
            record = c.c61.c34.train("Adjusted", config, rows, True)
            return dict(config=config, tests={}, training=c.base.encode(rows),
                        records=dict.fromkeys(c.base.ARMS, record))
        short, long = one(128), one(384)
        c.match(short, long)
        with self.assertRaises(AssertionError):
            bad = copy.deepcopy(long)
            bad["records"]["Adjusted"]["links"][0].pop()
            c.match(short, bad)
        with self.assertRaises(AssertionError):
            bad = copy.deepcopy(long)
            bad["records"]["Adjusted"]["trace"][0][127][1] = "xxxx"
            c.match(short, bad)

    def test_each_cohort_and_duration_required(self):
        checks = {a: dict(stream=True, strict=True, fair=True) for a in c.base.ARMS[1:]}
        receivers = {a: [dict(errors=int(a!="Adjusted"), retained=a=="Adjusted")] for a in c.base.ARMS}
        stats = {a: dict(receivers=receivers[a], calibration=dict(errors=0), acquire=dict(errors=0),
                         broken=dict(errors=int(a!="Adjusted"))) for a in c.base.ARMS}
        summary = dict(stats=stats, checks=checks, fair={"Adjusted": [0], "Raw": [1]}, rescued=[True])
        seeds = c.COHORTS["original"] + c.COHORTS["fresh"]
        cases = {f"{s}-visible-{f}-2": {d: dict(summary=copy.deepcopy(summary)) for d in c.DURATIONS}
                 for s, f in product(seeds, ["clean", "flips"])}
        self.assertTrue(c.decision(cases)["survives"])
        for seed, duration in product([3202, 6301], c.DURATIONS):
            fail = cases[f"{seed}-visible-clean-2"][duration]["summary"]["checks"]["Raw"]
            fail["fair"] = False
            self.assertFalse(c.decision(cases)["survives"])
            fail["fair"] = True
        cases["6301-visible-clean-2"]["Long"]["summary"]["stats"]["Adjusted"]["acquire"]["errors"] = 4
        verdict = c.decision(cases)
        self.assertTrue(verdict["survives"])
        self.assertFalse(verdict["tests"]["fresh"]["Long"]["lifetime"]["Raw"])


if __name__ == "__main__":
    unittest.main()
