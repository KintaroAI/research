"""Synthetic fixtures only. No external data or model required."""

import json
import tempfile
import unittest
from pathlib import Path

from .nolima import load


class NoLiMaTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.templates = self.root / "needlesets/needle_set.json"
        self.book = self.root / "haystack/rand_shuffle/rand_book_1.txt"
        self.templates.parent.mkdir(parents=True)
        self.book.parent.mkdir(parents=True)
        self.lines = [f"Line {i}." for i in range(256)]
        self.book.write_text("\n".join(self.lines), encoding="utf-8")
        self.row = {
            "id": "0099",
            "needle": "{CHAR} played the {1}.",
            "questions": {
                "onehop": "Who had {2}?",
                "twohop": "Who performed in {3}?",
                "twohop2": "Who read {4}?",
            },
            "character_set": ["Mira"],
            "tests": {"trial": {"input_args": ["cello", "a bow", "an orchestra", "bass clef"]}},
            "task_template": "Hidden prompt",
        }

    def cases(self, *rows):
        self.templates.write_text(json.dumps(rows), encoding="utf-8")
        return list(load(self.root))

    def test_all_variants_and_one_based_support(self):
        cases = self.cases(self.row)
        self.assertEqual(cases, list(load(self.root)))
        self.assertEqual(len({case.id for case in cases}), 6)
        self.assertEqual([len(case.records) for case in cases], [16, 256] * 3)
        questions = {"onehop": "Who had a bow?", "twohop": "Who performed in an orchestra?",
                     "twohop2": "Who read bass clef?"}
        for case in cases:
            query, = case.queries
            self.assertEqual(query.text, questions[query.group])
            self.assertEqual(query.answers, ("Mira",))
            self.assertEqual(query.at, len(case.records))
            expected = self.lines[:query.at]
            position, = query.support
            self.assertTrue(1 <= position <= query.at)
            expected[position - 1] += " Mira played the cello."
            self.assertEqual(tuple(expected), case.records)

    def test_paired_depth_and_name_across_sizes_hops_and_word_order(self):
        self.row["character_set"] = ["Mira", "Oz", "Anya"]
        inverse = dict(self.row, id="0099Inv", needle="The {1} was played by {CHAR}.")
        cases = self.cases(self.row, inverse)
        self.assertEqual(len(cases), 12)
        self.assertEqual(len({case.queries[0].answers for case in cases}), 1)
        bins = {(case.queries[0].support[0] - 1) * 16 // len(case.records) for case in cases}
        self.assertEqual(len(bins), 1)

    def test_fixed_isolated_targets(self):
        original = self.cases(self.row)
        cases = list(load(self.root, fixed=True))
        self.assertEqual(len(cases), len(original))
        for case, old in zip(cases, original):
            self.assertEqual(case.queries[0].text, old.queries[0].text)
            self.assertEqual(case.queries[0].answers, old.queries[0].answers)
            i, = case.queries[0].support
            self.assertEqual(case.records[i-1], "Mira played the cello.")
        for a, b in zip(cases[::2], cases[1::2]):
            self.assertEqual(a.records, b.records[:16])
            self.assertEqual(a.queries[0].support, b.queries[0].support)

    def test_arguments_used_only_by_the_questions(self):
        row = dict(self.row, needle="{CHAR} led the string section.",
                   questions={"onehop": "Who used {1}?"},
                   tests={"a": {"input_args": ["a bow"]}, "b": {"input_args": ["a score"]}})
        cases = self.cases(row)
        self.assertEqual([case.queries[0].text for case in cases],
                         ["Who used a bow?"] * 2 + ["Who used a score?"] * 2)

    def test_rejects_invalid_or_leaky_input(self):
        for change in ({"character_set": []}, {"needle": "{CHAR} {5}"},
                       {"needle": "{CHAR} {1.__class__}"}, {"tests": {"x": {}}},
                       {"questions": {"onehop": "Was it Mira?"}}, {"distractors": {}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.cases(dict(self.row, **change))
        with self.assertRaises(ValueError):
            self.cases(self.row, self.row)
        for text in ("Too short.", "mira\n" * 256):
            self.book.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                self.cases(self.row)
