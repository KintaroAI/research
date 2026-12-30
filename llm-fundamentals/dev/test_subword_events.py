"""Unit controls with synthetic data. Pass F257_CORPUS and F146_CACHE for tokenizer checks."""

from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

import subword_events as ev


def fixture():
    words = ["Then", "the", "to", "from", "gave", "handed", "got", "received",
             *ev.PILOT_PEOPLE, *ev.PILOT_OBJECTS]
    pieces = tuple((" " + w).encode() for w in words) + (b".",)
    def encode(text):
        return [words.index(w) for w in text[:-1].split()] + [len(words)]
    groups = [(a, b, o) for a, b in zip(ev.PILOT_PEOPLE[::2], ev.PILOT_PEOPLE[1::2])
              for o in ev.PILOT_OBJECTS]
    return ev._assemble("pilot", groups, encode, pieces, {}, {})


class TestEvents(unittest.TestCase):
    def setUp(self):
        self.panel = fixture()
        self.ids = self.panel.ids
        self.actors = self.panel.truth[..., [0, 2]]
        self.summary = np.eye(256)[self.actors]  # one-hot for donor and recipient

    def score(self, x=None, y=None, **kw):
        return ev.score(self.panel, self.summary if x is None else x, self.ids if y is None else y,
                        draws=32, **kw)

    def test_layout_and_roles(self):
        self.assertTrue(all(ev.qualify(self.panel).values()))
        expected = [" Then Bob gave the doll to Amy.", " Then Amy got the doll from Bob.",
                    " Then Bob handed the doll to Amy.", " Then Amy received the doll from Bob."]
        self.assertEqual([self.panel.text(row) for row in self.ids[0, :, 0]], expected)
        self.assertEqual(self.panel.text(self.ids[0, 3, 1]), " Then Bob received the doll from Amy.")
        stats = self.score(codes=self.actors)
        self.assertEqual(stats["hamming"]["opposite_order"]["strict"], 1)
        self.assertEqual(stats["retrieval"]["all"]["joint"]["ci95"], [1., 1.])
        self.assertEqual(stats["retrieval"]["all"]["comparisons"], 128)
        self.assertEqual(stats["usage"]["unique"], 8)
        self.assertGreaterEqual(len(stats["examples"]), 4)
        json.dumps(stats, allow_nan=False)

    def test_decoded_paraphrase(self):
        s = self.score(y=self.ids[:, [1, 0, 3, 2]])
        self.assertEqual(s["direct"]["exact_span"], 0)
        self.assertEqual(s["direct"]["event"], 1)
        self.assertEqual(s["retrieval"]["opposite_order"]["near_minus_far"]["estimate"], 1)

    def test_decoder_failures_use_source(self):
        # Swapped output and query agree with one another while both are wrong.
        s = self.score(y=self.ids[:, :, ::-1])
        self.assertEqual(s["direct"]["reversed_event"], 1)
        self.assertEqual(s["retrieval"]["all"]["joint"]["estimate"], 0)
        self.assertEqual(s["retrieval"]["all"]["near_minus_far"]["estimate"], -1)
        y = self.ids.copy()
        y[..., 4] = self.ids[np.arange(len(y)) ^ 1, :, :, 4]
        d = self.score(y=y)["direct"]
        self.assertEqual((d["event"], d["donor"], d["wrong_object"], d["recipient"]), (0, 1, 1, 1))
        y[..., 7] = 10000
        s = self.score(y=y)
        self.assertEqual(s["direct"]["out_of_vocab_count"], 64)
        self.assertEqual(s["direct"]["donor"], 0)
        self.assertEqual(s["direct"]["first_position"], 1)
        self.assertIsNone(s["retrieval"]["all"]["strict_if_both"])
        json.dumps(s, allow_nan=False)

    def test_order_copy(self):
        position = np.eye(64)[self.ids[..., [1, 6]]]
        s = self.score(x=position)
        self.assertEqual(s["raw"]["same_order"]["strict"], 1)
        self.assertEqual(s["raw"]["opposite_order"]["half_credit"], 0)
        self.assertEqual(s["role_contrast"]["all"]["half_credit"], .5)
        self.assertEqual(s["retrieval"]["all"]["near_minus_far"]["estimate"], 0)

    def test_constant_outputs_and_zero_vectors(self):
        s = self.score(y=np.broadcast_to(self.ids[0, 0, 0], self.ids.shape))
        self.assertEqual(s["retrieval"]["all"]["near_minus_far"]["estimate"], 0)
        z = self.score(x=self.summary * 0, codes=np.zeros_like(self.actors))
        self.assertEqual(z["retrieval"]["all"]["half_credit"]["ci95"], [.5, .5])
        self.assertEqual(z["raw"]["all"]["both_directions"], 0)
        self.assertEqual(z["hamming"]["all"]["tied"], 1)
        self.assertEqual(z["code_usage"]["reversal_collision"], 1)
        json.dumps(z, allow_nan=False)

    def test_center_and_template_bias(self):
        x = self.summary + 1e6
        s = self.score(x=x, center=np.full((2, 256), 1e6))
        self.assertEqual(s["primary"], "centered")
        self.assertEqual(s["raw"]["all"]["tied"], 1)
        self.assertEqual(s["centered"]["all"]["strict"], 1)
        offsets = np.arange(4).reshape(1,4,1,1,1)*1e6
        self.assertEqual(self.score(x=x+offsets)["role_contrast"]["all"]["strict"], 1)

    def test_reject_shuffled_shapes_or_nonfinite(self):
        with self.assertRaises(ValueError):
            self.score(y=self.ids[..., :-1])
        with self.assertRaises(ValueError):
            self.score(x=self.summary * np.nan)
        with self.assertRaises(ValueError):
            self.score(center=self.summary[0])
        with self.assertRaises(ValueError):
            self.score(codes=self.ids)

    def test_scan_boundary_and_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            content = b"xx THEN Bob gave the doll to AMY. x"
            inputs = {}
            for split in ("train", "validation", "report"):
                (Path(folder) / (split + ".bin")).write_bytes(content)
                inputs[split] = dict(sha=sha256(content).hexdigest(), nbytes=len(content))
            hits, hashes = ev._find_seen(folder, inputs, chunk=7)
            self.assertEqual(hits["train"], {b"then bob gave the doll to amy."})
            self.assertEqual(len(hashes), 3)
            inputs["train"]["sha"] = "bad"
            with self.assertRaises(ValueError):
                ev._find_seen(folder, inputs)


@unittest.skipUnless(os.environ.get("F257_CORPUS") and os.environ.get("F146_CACHE"), "Optional corpus audit")
class TestTokenizer(unittest.TestCase):
    def test_real_panels(self):
        panels = ev.build(os.environ["F257_CORPUS"], os.environ["F146_CACHE"])
        for key, g, digest in (
            ("pilot", 8, "bb90bcc73353d4ac83d4517170b54b38665f1c9d5767ea694599eef611073d3f"),
            ("report", 527, "cff25736493203dfcefe7781d58cc1e955952a713b4d9063f3cacc395d7d9428")):
            panel = panels[key]
            self.assertEqual(panel.ids.shape, (g, 4, 2, 8))
            self.assertEqual(panel.audit["ids_sha"], digest)
            self.assertTrue(all(ev.qualify(panel).values()))
        self.assertEqual(panels["report"].audit["excluded_by_split"], dict(train=1, validation=0, report=0))


if __name__ == "__main__":
    unittest.main()
