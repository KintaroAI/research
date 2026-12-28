import copy
from itertools import product
import unittest

import check_noisy_links as audit
import noisy_links as c


class NoisyLinks(unittest.TestCase):
    def setUp(self):
        self.cfg = c.c34.setup(6101)
        self.layout = self.cfg["layout"]

    def test_only_one_shared_error_per_source(self):
        clean = list(c.base.stream(6101, self.layout, False))
        self.assertEqual(clean, list(c.observed(6101, self.layout, False, 0)))
        last = set()
        for dose in c.DOSES:
            seen = set()
            for t, ((x, y), (original, truth)) in enumerate(
                    zip(c.observed(6101, self.layout, False, dose), clean, strict=True)):
                self.assertEqual(y, truth)
                for k, sender in enumerate(self.layout):
                    if x[sender] != original[sender]:
                        self.assertLess(t, 128)
                        self.assertIn(k, range(0, 16, 2))
                        seen.add((t, k % 8))
                    if t < 128 and k < 8:
                        self.assertEqual(x[sender], x[self.layout[k+8]])
            self.assertLessEqual(last, seen)
            if dose:
                self.assertLess(last, seen)
            last = seen

    def test_sensor_is_blind_to_targets(self):
        visible, hidden = [list(c.observed(6101, self.layout, h, 2)) for h in (False, True)]
        self.assertEqual([x for x, y in visible], [x for x, y in hidden])
        self.assertNotEqual([y for x, y in visible], [y for x, y in hidden])

    def test_audit_rejects_changed_target_or_copy(self):
        rows = c.base.encode(c.observed(6101, self.layout, False, 2))
        audit.check_sensor("6101", self.layout, False, 2, rows)
        for slot in [24, self.layout[8]]:
            original = rows[0]
            rows[0] = original[:slot]+str(1-int(original[slot]))+original[slot+1:]
            with self.assertRaises(AssertionError):
                audit.check_sensor("6101", self.layout, False, 2, rows)
            rows[0] = original

    def test_same_feedback_same_ranks_and_trajectory(self):
        rows = list(c.observed(6101, self.layout, False, 2))[:140]
        altered = copy.deepcopy(rows)
        fake_flips = [[0, 37, 64, 126, 127, 133] for _ in range(8)]
        for j, flips in enumerate(fake_flips):
            for t in flips:
                altered[t][1][j] ^= 1
        a = c.c34.train("Adjusted", dict(flips=fake_flips), rows, True)
        b = c.c34.train("Adjusted", {}, altered, False)
        self.assertEqual(a, b)
        for t in range(127, len(rows)):
            rows[t][1][:] = [1-v for v in rows[t][1]]
        rerun = c.c34.train("Adjusted", dict(flips=fake_flips), rows, True)
        for before, after in zip(a["trace"], rerun["trace"], strict=True):
            self.assertEqual(before[:128], after[:128])

    def test_rescue_requires_both_decoys_and_a_strict_adjusted_cut(self):
        for j in range(8):
            weak = j if j % 2 == 0 else (j+1) % 8
            strong = j if j % 2 else j+1
            weaker = [self.layout[weak], self.layout[weak+8]]
            stronger = [self.layout[strong], self.layout[strong+8]]
            decoys = self.layout[16:18]

            def profile(decoy_scores):
                scores = [0]*24
                for i in weaker:
                    scores[i] = 2
                for i in stronger:
                    scores[i] = 5
                for i, v in zip(decoys, decoy_scores, strict=True):
                    scores[i] = v
                kept = sorted(sorted(range(24), key=lambda p: -scores[p])[:4])
                return c.profile(self.layout, j, kept, scores)

            full, displacement = profile([1, 1]), profile([3, 3])
            self.assertTrue(c.is_rescue(j, full, displacement))
            for trial in ([1, 1], [2, 2], [3, 2], [3, 1]):
                self.assertFalse(c.is_rescue(j, full, profile(trial)))
            self.assertFalse(c.is_rescue(j, dict(full, cut_tie=True), displacement))

    def test_primary_requires_all_prediction_and_mechanism_checks(self):
        checks = {a: dict(stream=True, strict=True, fair=True) for a in c.base.ARMS[1:]}
        r = {"Adjusted": dict(receivers=[dict(errors=0, retained=True)]),
             "Raw": dict(receivers=[dict(errors=4, retained=False)])}
        case = dict(checks=checks, stats=r, rescued=[True], fair={"Adjusted": [1], "Raw": [2]})
        data = {f"{s}-visible-{f}-2": copy.deepcopy(case)
                for s, f in product(c.SEEDS, ("clean", "flips"))}
        self.assertTrue(c.decision(data)["advantage"])
        data["6102-visible-flips-2"]["checks"]["Raw"]["fair"] = False
        self.assertFalse(c.decision(data)["advantage"])
        data["6102-visible-flips-2"]["checks"]["Raw"]["fair"] = True
        data["6101-visible-clean-2"]["fair"]["Adjusted"] = [20]
        self.assertFalse(c.decision(data)["advantage"])
        data["6101-visible-clean-2"]["fair"]["Adjusted"] = [1]
        for f in ("clean", "flips"):
            data[f"6101-visible-{f}-2"]["rescued"] = [False]
        self.assertFalse(c.decision(data)["advantage"])


if __name__ == "__main__":
    unittest.main()
