"""Boundary checks for the background activity gate and its matched control."""

import itertools
import random
import unittest
from unittest.mock import patch

from check_hidden_neighbors import rows
import discount_activity as da


class TestBackground(unittest.TestCase):
    def test_exclude_proposed_pair(self):
        rng = random.Random(33)
        x = [rng.getrandbits(71) for _ in range(da.WIDTH)]
        reference = rows(x, 71)
        totals = da.population(x, 71)
        for a, b in ((3, 6), (17, 42), (63, 0)):
            expected = [sum(v for j, v in enumerate(row) if j not in (a, b)) for row in reference]
            self.assertEqual(da.others(totals, x, (a,b)), expected)
            for u, v in itertools.product((0, (1 << 71)-1), repeat=2):
                changed = x.copy()
                changed[a], changed[b] = u, v
                self.assertEqual(da.others(da.population(changed, 71), changed, (a,b)), expected)
        self.assertRaises(ValueError, da.others, totals, x, (7,7))

    def test_majority_table(self):
        self.assertEqual(da.high([0,31,32,62]), 12)
        for const in (0,1):
            self.assertEqual(da.majority_table([31,31], 1, const), [const, const])
            self.assertEqual(da.majority_table([31,32], 1, const), [1,0])
            self.assertEqual(da.majority_table([31,32], 2, const), [0,1])
        for bits in itertools.product((0,1), repeat=2):
            word = da.predict(bits, [0,31,32,62,33,30])
            self.assertEqual(da.bits(word,6), "".join(str(bits[i]) for i in (0,0,1,1,1,0)))

    def test_two_requirements(self):
        x = [0]*da.WIDTH
        for count, accepted in ((3, False), (4, True)):
            ones = (1 << count)-1
            check_x = [ones, ones] + x[2:]
            for old in (True,False):
                model = dict(keep=old, pair=[0,1], table=8, constant=0)
                improved = da.add_check(model, x, 0, da.population(x, da.N),
                                        check_x, ones, da.population(check_x, da.V))
                self.assertEqual(improved["gain_bg"], count)
                self.assertEqual(improved["keep"], accepted and old)
                self.assertEqual(improved["previous"], old)
                self.assertEqual(model["keep"], old)

    def test_training_reproduction(self):
        for seed in da.SEEDS:
            old, new, parents = da.prepare(seed)
            self.assertEqual(len(parents), da.CELLS)
            for task in da.TASKS:
                for src in da.SOURCES:
                    for a, b in zip(old[task][src], new[task][src], strict=True):
                        self.assertEqual(a["keep"], b["previous"])
                        self.assertEqual(b["keep"], a["keep"] and b["gain_bg"] >= 4)
                        self.assertEqual(a["constant"], b["constant"])
                        self.assertEqual(a["pair"], b["pair"])
                        self.assertEqual(a["table"], b["table"])
            old["and"]["visible"][0]["gain"] += 1
            self.assertRaises(RuntimeError, da.training_check, seed, old)

    def test_incremental_criteria(self):
        threshold = (8*da.TEST*da.CELLS+99)//100
        old = {"common": {"hidden": dict(accepted=28, deployed=0)}}
        revised = {"common": dict(visible=dict(kept_exact=32, delta=0, deployed=da.TEST*da.CELLS),
                                  hidden=dict(accepted=4, deployed=threshold, constant=threshold))}
        flags = da.gates(old, revised)["common"]
        self.assertTrue(all(flags.values()))
        old["common"]["hidden"]["accepted"] -= 1
        old["common"]["hidden"]["deployed"] += 1
        flags = da.gates(old, revised)["common"]
        self.assertFalse(flags["extra_refusals"])
        self.assertFalse(flags["gain"])

    def test_all_frozen_before_testing(self):
        events = []

        def prepare(seed):
            events.append(("fit",seed))
            return {}, {}, []

        def test(seed):
            events.append(("test",seed))
            raise StopIteration

        with patch.object(da, "prepare", prepare), patch.object(da, "fresh", test):
            self.assertRaises(StopIteration, da.experiment)
        self.assertEqual(events, [("fit",s) for s in da.SEEDS]+[("test",da.SEEDS[0])])


if __name__ == "__main__":
    unittest.main()
