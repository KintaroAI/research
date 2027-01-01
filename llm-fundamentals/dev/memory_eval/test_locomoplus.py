"""Synthetic LoCoMo-Plus fixtures. No public files required."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .locomoplus import load
from .schema import Query


def conversation(a, b):
    return {
        "qa": [{"answer": "hidden"}],
        "conversation": {
            "speaker_a": a, "speaker_b": b,
            "session_1_date_time": "2:30 pm on 1 March, 2024",
            "session_1": [{"speaker": a, "text": "Early.", "dia_id": "hidden"},
                          {"speaker": b, "text": "Hello.", "blip_caption": "hidden"}],
            "session_2_date_time": "2:30 pm on 8 March, 2024",
            "session_2": [{"speaker": a, "text": "Late."}],
            "session_3_date_time": "2:30 pm on 10 May, 2024",  # orphan in the source too
        },
    }


def example(gap="two weeks later", separator="\n"):
    return {
        "cue_dialogue": f"A: I gave up driving.{separator}B: Got it.",
        "trigger_query": "A: How can I get there?",
        "time_gap": gap, "relation_type": "goal",
        "model_name": "hidden", "scores": ["hidden"], "answer": "hidden",
    }


class LoCoMoPlusTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "locomo_plus.json"
        self.base = self.path.with_name("locomo10.json")
        self.histories = [conversation("Pia", "Val"), conversation("Sol", "Ren")]

    def cases(self, *rows):
        self.path.write_text(json.dumps(rows), encoding="utf-8")
        self.base.write_text(json.dumps(self.histories), encoding="utf-8")
        return list(load(self.path))

    def test_only_named_turns_visible_and_trigger_held_out(self):
        # The cue ties with session 1. It must follow both turns in that session.
        case, = self.cases(example())
        self.assertEqual(case.records, ("Pia: Early.", "Val: Hello.", "Pia: I gave up driving.",
                                        "Val: Got it.", "Pia: Late."))
        self.assertEqual(case.queries, (Query("Pia: How can I get there?", 5, (3, 4),
                                             None, "goal-interrupted"),))

    def test_round_robin_fresh_history_and_all_release_separators(self):
        cases = self.cases(*(example(separator=sep) for sep in ("\n", "\\n", " ")))
        self.assertEqual(len({case.id for case in cases}), 3)
        self.assertEqual(cases[1].records[2:4], ("Sol: I gave up driving.", "Ren: Got it."))
        self.assertEqual(cases[1].queries[0].text, "Sol: How can I get there?")
        self.assertEqual(cases[2].records, cases[0].records)

    def test_early_and_adjacent_cues(self):
        first, tied, vague = self.cases(example("about a month later"),
                                       example("one week later"), example("several months later"))
        self.assertEqual(first.queries[0].support, (1, 2))
        for case in (tied, vague):
            self.assertEqual(case.queries[0].support, (4, 5))
            self.assertEqual(case.queries[0].group, "goal-adjacent")

    def test_reject_exposed_trigger_or_ambiguous_support(self):
        for field, value in (("trigger_query", "A: Early."), ("trigger_query", "A: Ask B: secret"),
                             ("trigger_query", "A: Ask\\nB: secret"),
                             ("cue_dialogue", "A: Early.\nB: Got it.")):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.cases({**example(), field: value})

    def test_reject_broken_rows_and_histories(self):
        for field, value in (("trigger_query", "A: Ask\nB: hidden"), ("relation_type", "oops"),
                             ("cue_dialogue", "A: missing B"), ("time_gap", "unknown")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.cases({**example(), field: value})
        for field, value in (("session_2_date_time", "2:30 pm on 1 March, 2023"),
                             ("session_1", []), ("session_2", [{"speaker": "Pia"}])):
            self.histories = [conversation("Pia", "Val")]
            self.histories[0]["conversation"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.cases(example())
        self.histories = []
        with self.assertRaises(ValueError):
            self.cases(example())
