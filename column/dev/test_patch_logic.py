"""C113. CPU checks using fixture scenes distinct from setup, train and test."""
import unittest

import numpy as np
import torch

import patch_logic as p


class PatchTest(unittest.TestCase):
    def setUp(self):
        self.images, self.bits, self.target = p.render(*p.scenes(448, 2, 1, False))
        self.frames = torch.from_numpy(self.images)

    def test_frames(self):
        np.testing.assert_array_equal(p.read_pixels(self.images), self.bits)
        for row in range(32):
            self.assertEqual((abs(self.images[row]) == 1).sum(), 64)
            self.assertEqual(self.images[row].sum(dtype=np.float64), self.images[16*(row//16)].sum(dtype=np.float64))
        for column in self.target.T:
            self.assertEqual(column.sum(), 16)
        with self.assertRaises(ValueError):
            p.read_pixels(self.images * 0)

    def test_locality_and_absent_operand(self):
        for arm in p.ARMS:
            model = p.Network(arm, 51)
            with torch.no_grad():
                plane = model.encode(self.frames)
                logits = model.compare(plane, True).numpy()
            for k, ids in enumerate(p.QUADS):
                for j in range(4):
                    if j != k:
                        self.assertTrue(torch.equal(plane[0, ids], plane[1 << j, ids]))
            for j, (_, missing) in enumerate(p.PAIRS):
                paired = np.arange(32) ^ (1 << missing)
                np.testing.assert_array_equal(logits[paired, j+6], logits[:, j+6])
                np.testing.assert_array_equal(self.target[paired, j], 1-self.target[:, j])

    def test_oracle_and_damaged_plane(self):
        model = p.oracle()
        plane, logits = p.predict(model, self.frames)
        self.assertTrue(p.score(logits, self.bits, self.target)["passed"])
        np.testing.assert_array_equal(logits[:, :6] >= 0, self.target)
        with torch.no_grad():
            empty = model.compare(torch.zeros_like(torch.tensor(plane)), True).numpy()
        bad = p.score(empty, self.bits, self.target)
        self.assertEqual(bad["sides"], 64)
        self.assertEqual(bad["whole"], 4)
        self.assertFalse(bad["passed"])

    def test_matched_starts(self):
        c, r, linear = [p.Network(arm, 53) for arm in p.ARMS]
        for key, value in c.state_dict().items():
            self.assertEqual(torch.equal(value, r.state_dict()[key]), key != "sender.blocks.0.q.bias")
            if key.startswith("receiver."):
                self.assertTrue(torch.equal(value, linear.state_dict()[key]))
        self.assertEqual(sum(x.numel() for x in c.parameters()), 920)
        self.assertEqual(sum(x.numel() for x in linear.parameters()), 1224)

    def test_gradient_path(self):
        model = p.Network("Contrast", 37)
        labels = torch.tensor(self.target[:, :4], dtype=torch.float32)
        torch.nn.functional.binary_cross_entropy_with_logits(model(self.frames), labels).backward()
        self.assertTrue(all(x.grad is not None for x in model.parameters()))
        for part in (model.sender, model.receiver):
            self.assertGreater(part.blocks[0].q.bias.grad.abs().sum().item(), 0)
            self.assertGreater(part.blocks[1].q.bias.grad.abs().sum().item(), 0)
        self.assertFalse(any(t.requires_grad for t in model.buffers()))

    def test_disjoint_poses(self):
        for parity, n in [(0, 26), (1, 24)]:
            _, offsets = p.scenes(54, n, parity)
            self.assertTrue(((offsets.sum(-1) % 2) == parity).all())
            for k in range(4):
                _, counts = np.unique(offsets[:, k], axis=0, return_counts=True)
                np.testing.assert_array_equal(counts, [2]*(n//2))
        with self.assertRaises(ValueError):
            p.scenes(9, 1, 0)


if __name__ == "__main__":
    unittest.main()
