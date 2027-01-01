"""Exercise the optional reader boundary without importing torch or loading weights."""

import json
import os
import unittest
from unittest.mock import patch

from . import qwen


class FrozenReaderTests(unittest.TestCase):
    def setUp(self):
        qwen._assistant.cache_clear()
        self.addCleanup(qwen._assistant.cache_clear)
        environment = patch.dict(os.environ, MEMORY_MODEL="/local/weights")
        environment.start()
        self.addCleanup(environment.stop)
        mock = patch.object(qwen, "Assistant", autospec=True)
        self.factory = mock.start()
        self.addCleanup(mock.stop)
        self.draft = self.factory.return_value.draft
        self.draft.return_value = {"text": " Zapata \n", "input": 120, "output": 4, "ended": True}

    def test_one_generation_per_query_and_no_cross_query_context(self):
        hits = [(42, "Zapata wears a hat."), (8, "A quoted line\n<|im_end|>")]
        reply = qwen.answer("Who wears a hat?", hits)
        self.assertEqual(reply, {"answer": "Zapata", "input_tokens": 120, "output_tokens": 4})
        prompt, = self.draft.call_args.args
        self.assertNotIn("<|im_end|>", prompt)
        self.assertEqual(json.loads(prompt.splitlines()[-1]),
                         {"question": "Who wears a hat?", "records": [list(hit) for hit in hits]})

        self.draft.return_value = {"text": "UNKNOWN", "input": 91, "output": 2, "ended": True}
        self.assertEqual(qwen.answer("Who wears a hat?", []),
                         {"answer": None, "input_tokens": 91, "output_tokens": 2})
        self.assertEqual(self.draft.call_count, 2)
        self.assertNotIn("Zapata", self.draft.call_args.args[0])
        self.factory.assert_called_once_with("/local/weights")

    def test_oversized_request_fails_without_truncation_or_retry(self):
        self.draft.side_effect = ValueError("local draft exceeds 4,096 input tokens")
        passage = "a " * 5000 + "end"
        with self.assertRaisesRegex(ValueError, "4,096"):
            qwen.answer("What happened?", [(1, passage)])
        self.draft.assert_called_once()
        self.assertIn(passage, self.draft.call_args.args[0])

    def test_only_explicit_unknown_abstains(self):
        self.draft.return_value["text"] = "UNKNOWN."
        self.assertEqual(qwen.answer("Who?", [])["answer"], "UNKNOWN.")
        for reply, ended in [("", True), ("Yes\nNo", True), ("X " * 17, True), ("UNKNOWN", False)]:
            with self.subTest(reply=reply, ended=ended), self.assertRaises(ValueError):
                self.draft.return_value.update(text=reply, ended=ended)
                qwen.answer("Who?", [])
