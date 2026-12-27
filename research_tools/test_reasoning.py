"""Checks for the stored research reasoning benchmark."""

import unittest
from statistics import mean

from research_tools.reasoning import packets, score


class ReasoningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = packets.load("cases.json")

    def test_isolated_inputs(self):
        for name in packets.AUTHORS:
            task = packets.design(self.cases, name)
            for row in self.cases.values():
                self.assertEqual(task.count(packets.blind(row)), 1)
                for field in ("original", "evidence", "report", "plan", "threshold_basis"):
                    self.assertNotIn(row[field], task)

    def test_grading_at_threshold(self):
        # Reaching exactly 75% counts. Equal absolute errors can have unequal Brier scores.
        result = dict(numerator=3, denominator=4, threshold=75)
        self.assertEqual(score.forecast(result, dict(estimate=65, probability=75)), (10, 0.0625, 1))
        self.assertEqual(score.forecast(result, dict(estimate=85, probability=25)), (10, 0.5625, 0))
        self.assertEqual(score.paired([1.0] * 12), "+1.00 [+1.00, +1.00]")

    def test_review_order(self):
        for key in self.cases:
            orders = [packets.mapping(key, panel) for panel in score.PANELS + score.FOLLOWUP]
            self.assertEqual(len(set(tuple(row.values()) for row in orders)), 4)
            for order in orders:
                self.assertCountEqual(order.values(), [*packets.AUTHORS, "original"])

    def test_stored_scores(self):
        plans = score.responses(self.cases)
        ratings = score.reviews(self.cases)
        self.assertEqual(len(ratings), 4 * 7 * len(self.cases))
        current = score.summary(self.cases, plans, ratings)
        self.assertEqual(current, (packets.HERE / "SCORES.md").read_text())

    def test_upper_bound_for_late_edits(self):
        changes = packets.load("late_edits.json")
        self.assertEqual(len(changes), 6)
        ratings = score.reviews(self.cases)
        for key in changes:
            for panel in score.PANELS:
                ratings[panel, key, "candidate2"] = [2] * 5

        def average(key, group):
            return mean(sum(ratings[p, key, f"{group}{run}"])
                        for p in score.PANELS for run in (1, 2))

        best = {key: average(key, "candidate") for key in self.cases}
        self.assertAlmostEqual(mean(best.values()), 9.67, places=2)
        self.assertEqual(sum(value > average(k, "current") for k, value in best.items()), 6)
