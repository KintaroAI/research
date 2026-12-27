"""Synthetic checks for abstention, cost and the separation of validation and test."""

import random
import unittest
from unittest.mock import patch

import refuse_links as rl
import slow_decoys as sd


class TestRefusal(unittest.TestCase):
    def test_net_gain(self):
        predicted = dict(pair=[0, 1], table=8)
        mask = (1 << rl.VALIDATE)-1
        for wins, losses, keep in ((3, 0, False), (4, 0, True), (5, 2, False), (7, 3, True)):
            x = (1 << (wins+losses))-1
            y = (1 << wins)-1
            answer = rl.decision(predicted, 0, (x, mask), y)
            self.assertEqual(answer["keep"], keep)
            self.assertEqual(answer["gain"], wins-losses)
            self.assertEqual(answer["trace"], ("+"*wins + "-"*losses).ljust(rl.VALIDATE, "."))
            ones = (1 << rl.N)-1
            complement = rl.decision(predicted, ones, (mask ^ x, mask), mask ^ y)
            self.assertEqual(complement["constant"], 1)
            self.assertEqual(complement["trace"], answer["trace"])
        self.assertEqual(rl.decision(predicted, (1 << 256)-1, (0, 0), 0)["constant"], 0)

    def test_matched_design(self):
        for seed in rl.SEEDS:
            fit, validation, parents = rl.training(seed)
            archived, old_parents, decoys = sd.collection(seed)
            self.assertEqual(old_parents, parents)
            for task in sd.RULES:
                self.assertEqual(fit[task], (archived[task]["inputs"]["slow"], archived[task]["results"]))
            for task in rl.TASKS:
                for data in (fit, validation):
                    x, y = data[task]
                    for i, (a, b) in enumerate(parents):
                        target = x[a] ^ x[b] if task == "xor" else x[a] & x[b]
                        self.assertEqual(y["visible"][i], target)
                        self.assertNotEqual(target, y["hidden"][i])
                self.assertNotEqual(fit[task][0], validation[task][0])
            self.assertEqual(len(decoys), 32)
        rng = random.Random(32)
        for n in (rl.N, rl.VALIDATE):
            for task in ("common", "xor"):
                states = rl.schedule(task, n, rng)
                self.assertEqual(states.count("0"), n//2)
                self.assertEqual(states.count("1"), n//2)
                if task == "common":
                    self.assertTrue(all(a != b for a, b in zip(states, states[16:])))

    def test_no_refitting(self):
        x = [0] * rl.WIDTH
        bank = rl.learn(x, [0], x, [(1 << 128)-1])
        self.assertEqual(bank[0]["pair"], [0, 1])
        self.assertEqual(bank[0]["table"], 0)
        self.assertFalse(bank[0]["keep"])

    def test_cost_and_coverage(self):
        mask = (1 << rl.TEST)-1
        bank = [dict(pair=[0, 1], keep=keep, constant=0, table=8) for keep in (True, False)]
        metrics, _ = rl.evaluate(bank, [mask, mask], [mask, 0], [(0, 1)] * 2)
        self.assertEqual(metrics, dict(accepted=1, accepted_hits=rl.TEST, forced=rl.TEST,
                                       deployed=2*rl.TEST, constant=rl.TEST, delta=rl.TEST,
                                       forced_exact=2, kept_exact=1))
        metrics, _ = rl.evaluate(bank[1:], [mask, mask], [mask], None)
        self.assertEqual(metrics["delta"], -rl.TEST)
        self.assertIsNone(metrics["kept_exact"])
        self.assertEqual(metrics["accepted_hits"], 0)

    def test_gate_boundaries(self):
        total = rl.CELLS * rl.TEST
        visible = dict(kept_exact=28, delta=-(4*total//100), deployed=(95*total+99)//100)
        hidden = dict(accepted=4, deployed=2*total//100, constant=0)
        verdict = lambda: rl.checks({"and": dict(visible=visible, hidden=hidden)})["and"]
        self.assertTrue(all(verdict().values()))
        visible["kept_exact"] -= 1
        visible["delta"] -= 1
        visible["deployed"] -= 1
        hidden["accepted"] += 1
        hidden["deployed"] += 1
        self.assertFalse(any(verdict().values()))

    def test_no_test_generation_before_freeze(self):
        # Never generate evaluation samples during this unit test.
        events = []

        def prepare(seed):
            events.append(("learn", seed))
            return {}, []

        def test(seed):
            events.append(("test", seed))
            raise StopIteration

        with patch.object(rl, "prepare", prepare), patch.object(rl, "fresh", test):
            self.assertRaises(StopIteration, rl.experiment)
        self.assertEqual(events, [("learn", s) for s in rl.SEEDS] + [("test", rl.SEEDS[0])])


if __name__ == "__main__":
    unittest.main()
