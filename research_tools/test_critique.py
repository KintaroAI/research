"""Blind reviewer assignment and scoring for the plan amendment pilot."""
from collections import Counter
import unittest

from research_tools.critique import interpret, packets, score


class CritiqueTest(unittest.TestCase):
    def test_fresh_cases_and_balanced_labels(self):
        previous = packets.load("../reasoning/cases")
        cases = packets.load("cases")
        self.assertEqual(len(cases), 8)
        self.assertTrue({c["id"] for c in cases.values()}.isdisjoint(c["id"] for c in previous.values()))
        for batch in (1, 2):
            self.assertCountEqual([cases[k]["id"][0] for k in packets.keys(batch)], "FCSV")
        for key in cases:
            for letter in packets.LETTERS:
                self.assertCountEqual([packets.mapping(key, p)[letter] for p in range(1, 4)], packets.ARMS)

    def test_strict_majority(self):
        win, tie, loss = ({"a": x, "b": y} for x, y in [(1, 2), (1, 1), (2, 1)])
        self.assertEqual(score.compare([win, tie, tie], "a", "b"), ("T", (1, 2, 0)))
        self.assertEqual(score.compare([win, loss, win], "a", "b"), ("W", (2, 0, 1)))
        self.assertEqual(score.compare([tie, loss, loss], "a", "b"), ("L", (0, 1, 2)))

    def test_frozen_votes(self):
        self.assertEqual(score.scores(score.collect()), (packets.HERE / "VOTES.md").read_text())

    def test_readers_agree_and_recover_reported_counts(self):
        cases = packets.load("cases")
        results = []
        for panel in (1, 2):
            responses = packets.load(f"read{panel}")
            self.assertEqual(responses.keys(), cases.keys())
            results.append({(key, arm): responses[key][letter] for key in cases
                            for letter, arm in interpret.labels(key, panel).items()})
        self.assertEqual(*results)
        self.assertEqual(Counter(v for (k, arm), v in results[0].items() if arm == "solo"),
                         {"confirms": 3, "covered": 4, "qualifies": 1})
        self.assertEqual(Counter(v for (k, arm), v in results[0].items() if arm == "assisted"),
                         {"confirms": 4, "covered": 2, "unresolved": 2})
        self.assertEqual(results[0]["P4", "solo"], "qualifies")

    def test_recognition_intersection_keeps_full_denominator(self):
        measurements = packets.load("MEASUREMENTS")
        self.assertEqual(set(measurements), {c["id"] for c in packets.load("cases").values()})
        for world, totals in (("Discs", (618, 3, 2048)), ("A", (71, 0, 14336))):
            row = measurements["V482"][world]
            loss, gain, targets = totals
            self.assertEqual((row["loss_readable"], row["gain_readable"], row["targets"]), totals)
            self.assertLessEqual(loss + gain, row["readable_both"])
            self.assertEqual(row["net_points"], 100 * (loss - gain) / targets)
            self.assertEqual(row["substantial_on_readable"], world == "Discs")
