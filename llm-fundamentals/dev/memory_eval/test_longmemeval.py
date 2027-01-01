"""Synthetic LongMemEval records. No release data or network access required."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .longmemeval import load
from .schema import Query


def _row():
    return {
        "question_id": "private-id", "question_type": "multi-session",
        "question": "How many crates?", "answer": 9,
        "question_date": "2024/01/02 (Tue) 07:00",
        "haystack_dates": ["2024/01/01 (Mon) 12:00", "2024/01/02 (Tue) 20:00",
                           "2024/01/02 (Tue) 19:00"],
        "haystack_session_ids": ["a", "answer_decoy", "b"],
        "haystack_sessions": [
            [{"role": "user", "content": "I got five.", "has_answer": True},
             {"role": "assistant", "content": "Got it."}],
            [{"role": "user", "content": "A box.", "has_answer": True}],
            [{"role": "assistant", "content": "Four here.", "extra": "cue"}],
        ],
        "answer_session_ids": ["b", "a"],
    }


class LongMemEvalTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "sample.json"

    def cases(self, *rows):
        self.path.write_text(json.dumps(rows), encoding="utf-8")
        return list(load(self.path))

    def test_sessions_and_evaluator_only_labels(self):
        row = _row()
        case, = self.cases(row)
        self.assertEqual(case.records, (
            "2024-01-01\nuser: I got five.\nassistant: Got it.",
            "2024-01-02\nuser: A box.", "2024-01-02\nassistant: Four here."))
        self.assertEqual(case.queries, (
            Query("2024-01-02\nHow many crates?", 3, (1, 3), ("9",), "multi-session"),))

        # A changed target and misleading turn/ID labels must not change the inputs.
        row.update(answer_session_ids=["answer_decoy"], answer="a box")
        row["haystack_sessions"][0][0]["has_answer"] = False
        changed, = self.cases(row)
        self.assertEqual(changed.records, case.records)
        self.assertEqual(changed.queries[0].text, case.queries[0].text)
        self.assertEqual(changed.queries[0].support, (2,))
        self.assertEqual(changed.queries[0].answers, ("a box",))

    def test_abstention_overrides_nonempty_labels(self):
        present, absent = self.cases(_row(), dict(_row(), question_id="private-id_abs"))
        query, = absent.queries
        self.assertEqual((query.support, query.answers, query.group), ((), (), "abstention"))
        self.assertEqual(absent.records, present.records)
        self.assertEqual(query.text, present.queries[0].text)

    def test_repeated_distractors_do_not_shift_positions(self):
        row = _row()
        row.update(haystack_session_ids=["x", "x", "b"], answer_session_ids=["b"])
        case, = self.cases(row)
        self.assertEqual(case.queries[0].support, (3,))

    def test_reject_corrupt_histories(self):
        invalid = [
            dict(answer_session_ids=[]), dict(answer_session_ids=["missing"]),
            dict(answer_session_ids=["a", "a"]), dict(haystack_session_ids=["a", "b", "b"]),
            dict(haystack_sessions=[[], [], []]), dict(haystack_dates=_row()["haystack_dates"][:2]),
            dict(haystack_dates=_row()["haystack_dates"][::-1]),
            dict(question_date="2024/01/01 (Mon) 08:00"), dict(answer=False),
        ]
        for edit in invalid:
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                self.cases(dict(_row(), **edit))
        with self.assertRaises(ValueError):
            self.cases(_row(), _row())

    def test_incremental_array(self):
        row = _row()
        row["haystack_sessions"][2][0]["content"] = '"]}\\{' + "x" * (1 << 20)
        cases = self.cases(row, dict(_row(), question_id="another"))
        self.assertEqual(len(cases), 2)
        self.assertTrue(cases[0].records[-1].endswith(row["haystack_sessions"][2][0]["content"]))
        obj = json.dumps(_row())
        for data in ("", "[]", obj, "[" + obj, "[" + obj + ",]", "[" + obj + "]{}"):
            self.path.write_text(data, encoding="utf-8")
            with self.subTest(data=data[:10]), self.assertRaises(ValueError):
                list(load(self.path))
