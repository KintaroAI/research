"""Small deterministic CPU fixtures for the F592 order and reversal probes."""
import json
import unittest

import torch

from memory_geometry import alternatives, compare, geometry, unit_vectors, word_counts


LEFT = ("The key is in the red box. The coin is in the blue box.",
        "The coin is in the red box. The key is in the blue box.")
RIGHT = ("The blue box is with Alice. The red box is with Tom.",
         "The blue box is with Tom. The red box is with Alice.")
PANEL = [dict(left=l, right=r) for l in LEFT for r in RIGHT]


class Toy:
    device = "cpu"

    def encode(self, texts):
        assert texts == sorted(set(texts))
        x = torch.zeros(len(texts), 2, 256)
        for i, t in enumerate(texts):
            # In this tiny vocabulary, the two clauses bind either the key
            # or Alice to red or blue. Encode the red binding regardless of
            # order in slot 0, and whichever value comes first in slot 1.
            red = next(s for s in t.split(".") if "red" in s)
            for slot, clause in enumerate((red, t.split(".")[0])):
                x[i, slot, int("key" in clause or "Alice" in clause)] = 1
        # Slot 0 dominates. Drop one reconstruction to test denominators.
        x[:, 0] *= 2
        return x, [t != LEFT[0] for t in texts]


def first_value(x):
    assert x.device.type == "cpu" and not torch.is_grad_enabled()
    return x[:, 1:2].repeat(1, 4, 8)


class Geometry(unittest.TestCase):
    def test_transforms(self):
        self.assertEqual(alternatives(LEFT[0], "left", "paraphrase"),
                         ("The red box holds the key. The blue box holds the coin.",
                          "The red box holds the coin. The blue box holds the key."))
        self.assertEqual(alternatives(RIGHT[0], "right", "paraphrase"),
                         ("Alice has the blue box. Tom has the red box.",
                          "Tom has the blue box. Alice has the red box."))
        self.assertEqual(alternatives(LEFT[0], "left", "reorder"),
                         ("The coin is in the blue box. The key is in the red box.",
                          "The key is in the blue box. The coin is in the red box."))
        self.assertEqual(alternatives(RIGHT[0], "right", "reorder"),
                         ("The red box is with Tom. The blue box is with Alice.",
                          "The red box is with Alice. The blue box is with Tom."))

    def test_binding_and_position(self):
        summary, raw = geometry(PANEL * 3, Toy(), first_value)
        json.dumps([summary, raw], allow_nan=False)
        self.assertEqual(len(raw), 8)
        self.assertEqual(summary["left"]["reorder"]["exact"]["all"], 1)
        for role, texts in (("left", LEFT), ("right", RIGHT)):
            for objective in ("paraphrase", "reorder"):
                selected = [r["source"] for r in raw
                            if (r["role"], r["objective"]) == (role, objective)]
                self.assertEqual(selected, sorted(texts))
                stats = summary[role][objective]
                self.assertEqual(stats["n"], 2)
                self.assertEqual(stats["bag"]["ties"], 2)
                self.assertEqual(stats["writer"]["paired"], 1)
                self.assertEqual(stats["adapter"]["correct"], 2 if objective == "paraphrase" else 0)
        with self.assertRaisesRegex(ValueError, "assignment"):
            geometry(PANEL[:2], Toy(), first_value)

    def test_precision(self):
        bag = word_counts(["KEY, Key. COIN!", "coin key key"])
        self.assertTrue(torch.equal(bag[0], bag[1]))
        x = unit_vectors(torch.tensor([[1., 0.], [1., 1e-5]]))
        result = compare(x, torch.tensor([[0, 0, 1], [0, 1, 0], [0, 0, 0]]))
        self.assertTrue(0 < result[0]["gap"] < 1e-6)
        self.assertEqual(result[1]["gap"], -result[0]["gap"])
        self.assertEqual(result[2]["gap"], 0)
        with self.assertRaisesRegex(ValueError, "cosine"):
            unit_vectors(torch.zeros(1, 2))


if __name__ == "__main__":
    unittest.main()
