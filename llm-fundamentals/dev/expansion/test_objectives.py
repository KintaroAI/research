"""Tests for the overlap boundary, unknown content and training gradients."""
import unittest
import torch

from .base import leaves, splice
from .check_windows import _self_test
from .measure import fixture, reconcile
from .parent import agreement, erase
from .train import mask_schedule, schedule


class ObjectivesTest(unittest.TestCase):
    def test_window_mapping(self):
        ids = torch.arange(16)[None]
        windows = leaves(ids)
        torch.testing.assert_close(windows[0, 1], ids[0, 4:12])
        slots = windows.view(1, 3, 2, 4)
        torch.testing.assert_close(splice(slots[:, [0, 2]]), slots[:, 1])

    def test_fixture(self):
        self.assertTrue(fixture())
        _self_test()

    def test_consensus_combines_probabilities(self):
        # The average distribution can select a token that neither ranks first.
        p = torch.full((1, 3, 8, 3), 1/3)
        p[0, 0, 4] = torch.tensor([.53, .02, .45])
        p[0, 1, 0] = torch.tensor([.03, .52, .45])
        p[0, 1, 4] = torch.tensor([.05, .9, .05])
        p[0, 2, 0] = torch.tensor([.55, .2, .25])
        each, fused = reconcile(p.log(), audit=True)
        self.assertEqual((int(each[0, 0, 4]), int(each[0, 1, 0])), (0, 1))
        self.assertEqual(int(fused[0, 4]), 2)
        self.assertEqual(int(fused[0, 8]), 1)

    def test_agreement_only_shared_positions(self):
        logits = torch.zeros(2, 3, 8, 7)
        logits[:, 0, :4, 0] = 20.
        logits[:, 2, 4:, 1] = 12.
        self.assertAlmostEqual(float(agreement(logits)), 0.)
        logits[:, 1, 3, 5] = 4.
        logits.requires_grad_()
        agreement(logits).backward()
        g = logits.grad.abs().sum(-1)
        self.assertTrue((g[:, 0, 7] > 0).all() and (g[:, 1, 3] > 0).all())
        self.assertTrue((g[:, 0, :4] == 0).all() and (g[:, 2, 4:] == 0).all())

    def test_mask_is_upstream(self):
        x = torch.randn(4, 3, 2, 256, requires_grad=True)
        drop = torch.arange(-1, 3)
        changed = erase(x, drop)
        changed.sum().backward()
        for i, slot in enumerate(drop):
            for j in range(3):
                want = int(slot != j)
                self.assertTrue((x.grad[i, j] == want).all())
                torch.testing.assert_close(changed[i, j], x[i, j]*want)

    def test_schedule(self):
        self.assertAlmostEqual(schedule(300, 12000, .0003), .0003)
        self.assertAlmostEqual(schedule(12000, 12000, .0003), .00003)

    @unittest.skipUnless(torch.cuda.is_available(), 'needs CUDA')
    def test_mask_fraction(self):
        self.assertEqual(mask_schedule(96, True).add(1).bincount().tolist(), [48, 12, 24, 12])
        self.assertEqual(mask_schedule(96, False).add(1).bincount().tolist(), [96])
