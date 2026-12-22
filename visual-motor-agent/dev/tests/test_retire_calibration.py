"""Task 00341. Substitution losses are for the same fresh example before updates."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import retire_calibration as R


def test_paired_low_error_roles_follow_majority_and_exclude_skips():
    counts = np.array([8, 10, 4])
    np.testing.assert_array_equal(R.peers(counts, np.array([3, 6, 2])), [2, 3, 0, 3])
    np.testing.assert_array_equal(R.peers(counts, np.array([0, 0, 4])), [1, 0, 3, 3])
    with pytest.raises(ValueError, match="two"):
        R.peers(counts, np.zeros(3))


def test_cost_is_ratio_of_totals_and_skips_are_not_competitions():
    t = R.Totals()
    t.add(0, 0, 2, np.array([[1., 0.], [5., 0.]]))
    t.add(0, 0, 2, np.array([[1., 8.], [4., 1.]]))
    t.add(2, 3, 3, None)
    t.add(1, 1, 3, None)
    with pytest.raises(ValueError, match="both"):
        t.result(np.array([0, 0, 3, 1]))
    t.add(2, 2, 0, np.array([[1., 0.], [2., 0.]]))
    row = t.result(np.array([0, 0, 3, 1, 2]))
    assert row == dict(retire=0, survivor=2, ratio=[1., None, 2.],
                       self_loss=[10., 0., 1.], peer_loss=[10., 0., 2.],
                       probes=5, samples=[2, 0, 1], no_peer=1, blocked=1,
                       blocked_by_slot=[0, 0, 1], writes=[2, 1, 1])


def test_peer_uses_its_own_values_and_restores_the_active_network():
    live = torch.tensor([3., 2.])
    codec = SimpleNamespace(codes=lambda x: x.float(), paint=lambda x: x)
    net = SimpleNamespace(ahead_block=lambda x: live[1].expand(1, 8))
    learner = SimpleNamespace(codec=codec, net=net, ids=torch.tensor([1]),
                              private=torch.tensor([2.]), live=live)
    bank = SimpleNamespace(learner=learner, active=0, values=torch.tensor([[1.], [4.], [5.]]))
    batch = torch.zeros((1, 32), dtype=torch.uint8)
    assert R.substitute(bank, 2, batch).tolist() == [25., 25.]
    assert live.tolist() == [3., 2.]
    def fail(x):
        assert live.tolist() == [3., 4.]
        raise RuntimeError("Prediction failed")

    net.ahead_block = fail
    with pytest.raises(RuntimeError):
        R.substitute(bank, 1, batch)
    assert live.tolist() == [3., 2.]
    with pytest.raises(ValueError, match="inactive"):
        R.substitute(bank, 0, batch)
