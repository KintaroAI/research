"""Synthetic generator and corruption checks. No models or archived runs."""
import unittest

import memory_boxes as boxes
from . import read_cases
from .drift_cases import CELLS, SPLITS, events, grammar, queries, unique, validate, validate_events

OLD = "Alice Bob Tom Jane Jack Kate Sam Ben Amy Max Tim John Rose Emma Grace Mark".split()
NEW = "Sarah David Lisa Jeff Joe James June Eric Susan Adam Mary Paul Andy Chris Dan Alex".split()
SUBSTITUTE = dict(zip(OLD, NEW, strict=True))


class DriftCases(unittest.TestCase):
    def test_f627_identity(self):
        for split in SPLITS:
            self.assertEqual(events(split, "old"), read_cases.events(split))
            if split != "train":
                self.assertEqual(list(queries(split, "old")), list(read_cases.queries(split, "owner")))

    def test_split_grid_and_slots(self):
        self.assertEqual(boxes.PEOPLE, OLD)
        for cell in CELLS:
            observed = set()
            for split, distinct, pairs in (("train", 2688, 84), ("pilot", 60, 9), ("test", 384, 24)):
                items = events(split, cell)
                self.assertEqual(validate_events(items, split, cell), distinct)
                self.assertEqual(len(unique(items)), distinct)
                names = {frozenset(grammar(event)) for event in items}
                self.assertEqual(len(names), pairs)
                self.assertTrue(observed.isdisjoint(names))
                observed.update(names)
                if split == "train":
                    cast = NEW if cell in ("names", "new") else OLD
                    for pos in (0, 6):
                        self.assertEqual({s[:-1].split()[pos] for s in items}, set(cast))
                for a, b in zip(read_cases.events(split), items, strict=True):
                    words = a[:-1].split()
                    if cell in ("names", "new"):
                        words[0], words[6] = SUBSTITUTE[words[0]], SUBSTITUTE[words[6]]
                    if cell in ("verbs", "new"):
                        words[1] = {"gave": "handed", "received": "took"}[words[1]]
                    self.assertEqual(b, " ".join(words) + ".")

    def test_owners_and_controls(self):
        for split, size in (("pilot", 128), ("test", 1024)):
            original = list(read_cases.queries(split, "owner"))
            for cell in CELLS:
                rows = list(queries(split, cell))
                self.assertEqual(validate(rows, split, cell), size)
                archive = unique(events(split, cell))
                for i, (r, source) in enumerate(zip(rows, original, strict=True)):
                    self.assertEqual(r.keys(), source.keys())
                    for key in source.keys() - {"event", "gold"}:
                        self.assertEqual(r[key], source[key])
                    self.assertEqual(archive[r["address"]["Text"]], r["event"])
                    self.assertEqual(archive[r["address"]["ReverseText"]], rows[i ^ 4]["event"])
                    self.assertEqual(archive[r["address"]["Fixed"]], rows[i & ~4]["event"])
                    x, verb, _, _, _, _, y = r["event"][:-1].split()
                    before, after = (y, x) if verb in ("received", "took") else (x, y)
                    self.assertEqual(r["gold"], (before, after)[i % 2])
                    for mask in (1, 2, 4):
                        self.assertNotEqual(r["gold"], rows[i ^ mask]["gold"])

    def test_grammar(self):
        self.assertEqual(grammar("Sarah handed the green box to David."), ("Sarah", "David"))
        self.assertEqual(grammar("Sarah took the green box from David."), ("David", "Sarah"))
        for bad in ("Sarah took the green box to David.", "Sarah handed the green box from David.",
                    "Sarah took the green box from Alice.", "Sarah took the green box from Sarah.",
                    "Sarah took the green box from David", "Sarah took the purple box from David."):
            with self.assertRaises(ValueError):
                grammar(bad)

    def test_wrong_splits_and_records(self):
        records = events("pilot", "new")
        for bad in (records[:-1], records[1:] + records[:1], events("pilot", "verbs"),
                    [events("train", "new")[0]] + records[1:]):
            with self.assertRaises(ValueError):
                validate_events(bad, "pilot", "new")
        with self.assertRaises(ValueError):
            list(queries("train", "new"))
        with self.assertRaises(ValueError):
            events("other", "new")
        with self.assertRaises(ValueError):
            events("test", "unknown")

    def test_corruption(self):
        rows = list(queries("pilot", "new"))
        row = rows[0]
        for bad in (rows[:-1], rows[:-1] + rows[:1]):
            with self.assertRaises(ValueError):
                validate(bad, "pilot", "new")
        for key, value in (("gold", rows[1]["gold"]), ("event", rows[4]["event"]),
                           ("order", 1), ("verb", False), ("suffix", rows[1]["suffix"]),
                           ("display", 1), ("assignment", 1)):
            with self.assertRaises(ValueError):
                validate([dict(row, **{key: value})] + rows[1:], "pilot", "new")
        for k, v in row["address"].items():
            bad = dict(row["address"], **{k: 0 if v is None else None})
            with self.assertRaises(ValueError):
                validate([dict(row, address=bad)] + rows[1:], "pilot", "new")
