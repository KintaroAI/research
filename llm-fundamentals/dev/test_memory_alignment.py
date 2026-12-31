"""CPU-only F593 fixtures with exact assignments, independent of learned weights."""
import json
import unittest

import torch

from memory_alignment import OBJECTIVES, alignment, block_scores, blocks, choices
from test_memory_geometry import LEFT, RIGHT, PANEL


class BindingWriter:
    device = "cpu"

    def encode(self, texts):
        # For each clause store distinct three-dimensional color and value
        # features. Averaging all four features must lose all bindings.
        assert texts == sorted(set(texts))
        x = torch.zeros(len(texts), 2, 256)
        for i, t in enumerate(texts):
            for j, clause in enumerate(t[:-1].split(". ")):
                for position, bit in enumerate(("red" in clause,
                                                "key" in clause or "Alice" in clause)):
                    start = position * 3
                    x[i, j, start:start+3] = torch.tensor([1+bit, 2-bit, 1])
        return x, [t != RIGHT[0] for t in texts]


def adapter(x):
    assert x.device.type == "cpu" and not torch.is_grad_enabled()
    content = torch.zeros(len(x), 4, 2048)
    content[:, :, :3] = x[:, :, :6].reshape(len(x), 4, 3)
    return content


class Alignment(unittest.TestCase):
    def test_verbs(self):
        self.assertEqual(choices(LEFT[0], "left", "verbs"),
                         ("The key lies in the red box. The coin lies in the blue box.",
                          "The coin lies in the red box. The key lies in the blue box."))
        self.assertEqual(choices(RIGHT[0], "right", "verbs_reorder"),
                         ("The red box belongs to Tom. The blue box belongs to Alice.",
                          "The red box belongs to Alice. The blue box belongs to Tom."))

    def test_independent_max_and_scale(self):
        # Third record matches the source only after reversing. An independent
        # maximum for the foil must turn the first trial into an exact tie.
        x = torch.tensor([[[1., 0.], [0., 9.]], [[2., 0.], [0., 1.]],
                          [[0., 1.], [7., 0.]], [[1., 0.], [1., 0.]]])
        fixed, best = block_scores(blocks(x), torch.tensor([[0, 1, 2], [0, 2, 3]]))
        self.assertEqual(fixed[0]["gap"], 1.)
        self.assertEqual(best[0]["gap"], 0.)
        self.assertEqual(fixed[1]["gap"], -.5)
        self.assertEqual(best[1]["gap"], .5)
        self.assertEqual(best[1]["reversed_same"], 1.)
        with self.assertRaisesRegex(ValueError, "cosine"):
            blocks(torch.zeros(1, 2, 256))

    def test_search(self):
        summary, raw = alignment(PANEL * 2, BindingWriter(), adapter)
        json.dumps([summary, raw], allow_nan=False)
        self.assertEqual(len(raw), 16)
        for role in ("left", "right"):
            for obj in OBJECTIVES:
                result = summary[role][obj]
                self.assertEqual(result["n"], 2)
                self.assertEqual(result["exact"]["source"], 1 if role == "right" else 2)
                self.assertEqual(result["adapter_mean"]["ties"], 2)
                self.assertEqual(result["adapter_mean"]["paired"], 0)
                self.assertEqual(result["adapter_product"]["paired"], 1)
                fixed = 0 if "reorder" in obj else 2
                for name in ("writer", "adapter"):
                    self.assertEqual(result[name+"_aligned"]["correct"], fixed)
                    self.assertEqual(result[name+"_max"]["paired"], 1)
        with self.assertRaisesRegex(ValueError, "assignment"):
            alignment(PANEL[:2], BindingWriter(), adapter)


if __name__ == "__main__":
    unittest.main()
