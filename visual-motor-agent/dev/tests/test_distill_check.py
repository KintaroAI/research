"""Task 00346. Check summary selection, generated context timing and objective."""
import numpy as np
import pytest
import torch

import distill_check as D


def test_draw_order_uses_applied_writes_even_after_discard():
    writes = np.array([2]*7+[0, 3, 1, 3]+[2]*3+[0]*5+[2]*6+[3], np.uint8)
    np.testing.assert_array_equal(D.draw_ticks(writes), [12, 25])
    assert not (D.H.ledger(writes, 3)["status"] == D.H.STORED).any()


def test_plane_statistics_ignore_unselected_windows_and_targets():
    chosen = np.array([2, 2, 3, 0, 1, 2], np.uint8)
    clips = np.arange(34, dtype=np.float32)[:, None, None, None]
    stats, rms = D.pooled(clips, chosen, 1)
    expected = np.r_[1:25:4, 5:29:4]
    assert stats["count"] == 12 and rms == 4
    np.testing.assert_allclose(stats["mean"].item(), expected.mean())
    np.testing.assert_allclose(stats["std"].item(), expected.std())
    clips[[0, 2, 3, 29, 33]] = 1e6
    other, _ = D.pooled(clips, chosen, 1)
    for k in stats:
        np.testing.assert_array_equal(stats[k], other[k], strict=True)


def test_rolled_context_contains_six_new_planes_then_two_targets():
    class Teacher:
        def ahead_block(self, z):
            return torch.tensor([1., 2.]).view(1, 2, 1, 1, 1)
    stats = dict(mean=np.float32(3.), std=np.float32(.5))
    raw, first = D.generate(Teacher(), "Raw", stats, 4, "cpu")
    roll, final = D.generate(Teacher(), "Roll", stats, 4, "cpu")
    original = np.random.default_rng([346, 4]).standard_normal(raw.shape, dtype=np.float32)
    np.testing.assert_array_equal(raw.numpy(), original*.5+3.)
    torch.testing.assert_close(first, roll[:, :2])
    expected = raw[:, -1:]+torch.arange(1, 9).view(1, 8, 1, 1, 1)
    torch.testing.assert_close(torch.cat((roll, final), 1), expected)
    assert not roll.requires_grad and not final.requires_grad


def test_current_loss_remains_separate_and_combined_gradient_counts_auxiliary_once():
    class Codec:
        def codes(self, x):
            return (x[:, ::4].float()/255).unsqueeze(2)
        def paint(self, z):
            return z.squeeze(2).repeat_interleave(4, dim=1)
    class Model:
        def __init__(self):
            self.scale = torch.tensor(1., requires_grad=True)
        def ahead_block(self, z):
            return self.scale*torch.ones_like(z[:, :2])
    model = Model()
    batch = torch.zeros(1, 32, 1, 1, dtype=torch.uint8)
    example = torch.zeros((1, 6, 1, 1, 1)), torch.full((1, 2, 1, 1, 1), 3.), np.array([4., 4.], np.float32)
    loss, recorded = D.objective(Codec(), model, batch, example)
    np.testing.assert_array_equal(recorded.numpy(), [1., 1.])
    loss.backward()
    assert loss.item() == 10 and model.scale.grad.item() == -4
    with pytest.raises(AssertionError):
        D.objective(Codec(), model, batch, (*example[:2], np.zeros(2, np.float32)))


def test_separate_protection_and_rollout_gates():
    def scores(food, a=89., poison=64.):
        return {str(t): {"Key": {"pct": dict(Discs=food, A=a, poison=poison)}} for t in D.R.SAVES}
    reports = dict(Raw=dict(proceed=True, sustained=True, rows=scores(61, 90., 65.)),
                   Roll=dict(proceed=False, sustained=True, rows=scores(62)))
    assert D.decision(reports, scores(60), D.R.SAVES)["rollout"]
    reports["Raw"]["rows"] = scores(61.1)
    summary = D.decision(reports, scores(60), D.R.SAVES)
    assert summary["protected"] and not summary["rollout"]
    reports["Raw"]["rows"] = scores(61, poison=65.1)
    assert not D.decision(reports, scores(60), D.R.SAVES)["rollout"]
    assert not D.decision(reports, scores(60, a=90.1), D.R.SAVES)["protected"]
    assert not D.decision(reports, {}, D.R.SAVES[:6])["protected"]
    reports["Raw"]["proceed"] = False
    with pytest.raises((AssertionError, ValueError)):
        D.decision(reports, scores(60), D.R.SAVES)
