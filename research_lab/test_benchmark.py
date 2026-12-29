"""Guardrails for the open predictor fixture. Runs on the CPU with the standard library."""

from collections import Counter
import json
import pickle
import random
import unittest

from research_lab import benchmark as bench


class Recorder:
    def __init__(self):
        self.events = []

    def predict(self, prefix):
        self.events.append(("predict", prefix))
        return 0

    def learn(self, prefix, answer):
        self.events.append(("learn", prefix, answer))


class MutableReader:
    def __init__(self):
        self.count = 0

    def predict(self, prefix):
        self.count += 1
        return self.count

    def learn(self, prefix, answer):
        raise AssertionError("Frozen probe received feedback")


class BenchmarkTests(unittest.TestCase):
    def test_disjoint_routes_balanced_cues_and_reversed_order(self):
        for seed in (123, 8123, 12894):
            stream, probes = bench._fixture(seed)
            operations = dict(probes["single"])
            old = dict(probes["old"])
            seen = set()
            for name in ("old", "new", "unseen"):
                routes = {(a, b) for (x, a, b), y in probes[name]}
                self.assertEqual(len(routes), 4)
                self.assertTrue(seen.isdisjoint(routes))
                seen.update(routes)
                for position in (1, 2):
                    self.assertEqual(Counter(p[position] for p, _ in probes[name]),
                                     Counter({op: 8 for op in range(4)}))
                self.assertEqual(Counter(y for _, y in probes[name]),
                                 Counter({x: 4 for x in range(8)}))
                for (x, a, b), y in probes[name]:
                    self.assertEqual(y, operations[operations[x, a], b])
                    if name == "unseen":
                        self.assertNotEqual(y, old[x, b, a])
            for phase, epochs in stream.items():
                for epoch in epochs:
                    self.assertCountEqual(epoch, probes["old" if phase == "return" else phase])

    def test_only_prefix_then_feedback_on_live_instance(self):
        recorder = Recorder()
        bench.evaluate(lambda: recorder, seed=30)
        stream, _ = bench._fixture(30)
        expected = []
        for epochs in stream.values():
            for epoch in epochs:
                for prefix, answer in epoch:
                    self.assertIs(type(prefix), tuple)
                    self.assertIn(len(prefix), (2, 3))
                    expected.extend([("predict", prefix), ("learn", prefix, answer)])
        self.assertEqual(recorder.events, expected)

    def test_frozen_questions_cannot_change_one_another(self):
        snapshot = pickle.dumps(MutableReader())
        row = bench._score([((0, 1), 1)] * 4, snapshot=snapshot)
        self.assertEqual(row, {"correct": 4, "total": 4, "accuracy": 1.0})

    def test_controls_separate_acquisition_retention_recovery_and_order(self):
        for seed in (123, 8123):
            controls = bench.run(seed)["results"]
            for result in controls.values():
                cost = result["cost"]
                self.assertEqual(cost["online_predictions"], 416)
                self.assertEqual(cost["feedback_calls"], 416)
                self.assertEqual(cost["frozen_predictions"], 288)
                self.assertGreater(cost["peak_checkpoint_bytes"], 0)
                self.assertGreaterEqual(cost["online_ns"], 0)
            small = controls["lookup_32"]
            full = controls["lookup_all"]
            for phase in ("old", "new", "return"):
                self.assertEqual([s["correct"] for s in small["online"][phase]], [4, 32, 32, 32])
            self.assertEqual(small["frozen"]["before_absence"]["old"]["correct"], 32)
            self.assertEqual(small["frozen"]["before_return"]["old"]["correct"], 4)
            self.assertEqual(small["frozen"]["after_return"]["old"]["correct"], 32)
            self.assertEqual(small["frozen"]["after_return"]["new"]["correct"], 4)
            self.assertEqual(full["frozen"]["before_return"]["old"]["correct"], 32)
            for name, result in controls.items():
                unseen = result["frozen"]["before_return"]["unseen"]
                self.assertEqual(unseen["total"], 32)
                self.assertEqual(unseen["accuracy"], 1.0 if name == "supplied_order" else 0.125)

    def test_invalid_output_rejected_before_learning(self):
        model = Recorder()
        for value in (-1, 8, True, 0.5):
            model.predict = lambda prefix: value
            with self.assertRaises(ValueError):
                bench._score([((0, 1), 0)], model=model)
        self.assertEqual(model.events, [])

    def test_reproducible_stream_and_scores(self):
        original = random.getstate()
        first, second = bench.run(123), bench.run(123)
        self.assertEqual(random.getstate(), original)
        self.assertEqual(json.loads(json.dumps(first, allow_nan=False)), first)
        for result in (first, second):
            for control in result["results"].values():
                control["cost"].pop("online_ns")
        self.assertEqual(first, second)
        self.assertNotEqual(first["stream_sha256"], bench.run(124)["stream_sha256"])


if __name__ == "__main__":
    unittest.main()
