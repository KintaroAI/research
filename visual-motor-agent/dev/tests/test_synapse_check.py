"""Task 00337. Independent checks for the two fixed masks and 6k comparison."""
import numpy as np
import pytest
import torch

import synapse_check as C


def test_partition_only_counts_whole_private_tensors_in_storage_order():
    net = torch.nn.Sequential(torch.nn.Linear(4, 2), torch.nn.Linear(2, 6))
    ids = np.r_[8:10, 22:28]
    np.testing.assert_array_equal(C.partition(net, ids), [2, 6])
    with pytest.raises(ValueError):
        C.partition(net, ids[1:])


def test_ranked_uses_displacement_and_scale_stable_ties_separately_per_tensor():
    values = np.array([-4, 0, 2, 8, 1, 1, 1, 1], np.float32)
    inherited = np.array([0, 2, 2, 8, 0, 0, 0, 0], np.float32)
    second = np.array([1, 9, 12, 12, 1, 1, 1, 1], np.float32)
    result = C.masks(np.array([4, 4]), values, second, inherited)
    np.testing.assert_array_equal(np.flatnonzero(result["Ranked"]), [0, 1, 4, 5])
    rng = np.random.default_rng(335)
    expected = np.sort(np.r_[rng.permutation(4)[:2], 4+rng.permutation(4)[:2]])
    np.testing.assert_array_equal(np.flatnonzero(result["Shuffled"]), expected)


def test_protection_catches_moment_drift_even_if_values_unchanged():
    def state():
        return np.zeros((3, 2)), np.zeros((3, 2, 2)), np.zeros(3, np.int64)
    a, b = state(), state()
    b[0][1, 0] = 1.
    b[1][1, 0, 0] = 2.
    b[2][1] = 1
    frozen = np.array([False, True])
    C.protected({0: a, 500: b}, frozen)
    b[1][1, 1, 1] = 1.
    with pytest.raises(ValueError):
        C.protected({0: a, 500: b}, frozen)


def test_replay_projects_editable_ids_without_resetting_protected_opening(monkeypatch):
    ids = np.array([2, 4, 6])
    v = np.arange(9, dtype=np.float32).reshape(3, 3)
    m = np.arange(18, dtype=np.float32).reshape(3, 2, 3)
    start = dict(weights=torch.zeros(8))
    states = {0: (v, m, np.ones(3, dtype=np.int64))}
    calls = []

    def run(codec, net, fixed, active, frames, writes, loss, reduced):
        np.testing.assert_array_equal(active, [2, 6])
        np.testing.assert_array_equal(fixed["weights"].numpy(), [0, 0, 0, 0, 4, 0, 0, 0])
        np.testing.assert_array_equal(reduced[0][0], v[:, ::2])
        np.testing.assert_array_equal(reduced[0][1], m[:, :, ::2])
        calls.append(True)
    monkeypatch.setattr(C.Q, "replay_first", run)
    args = None, None, start, ids, None, np.array([3, 1]), None, states, np.array([False, True, False])
    C.replay_masked(*args)
    assert calls and start["weights"].count_nonzero() == 0


def test_gate_checks_e_tolerance_and_either_arm_can_qualify():
    def p(d, e, joint=60):
        return dict(joint=joint, D=d, E=e, Discs=45)
    assert C.gate(p(20, 70), p(15, 75))["proceed"]
    assert not C.gate(p(20, 70), p(15, 75.1))["proceed"]
    assert not C.gate(p(20, 69), p(15, 69))["proceed"]
    assert not C.gate(p(20, 75), p(15.1, 75))["proceed"]
    assert C.gate(p(10, 80), p(80, 80))["proceed"]
    assert not C.gate(p(10, 80), p(80, 80, 59.99))["proceed"]


def test_one_missed_late_reading_invalidates_only_affected_arm():
    ticks = C.C.SAVES
    p = dict(joint=60, D=80, E=80, Discs=45)
    scores = {a: {str(t): {"Key": {"pct": p.copy()}} for t in ticks} for a in C.ARMS}
    scores["Ranked"]["44000"]["Key"]["pct"]["D"] = 79.9
    vector = np.zeros((3, 2)), np.zeros((3, 2, 2)), np.ones(3, np.int64)
    states = {a: dict.fromkeys(ticks, vector) for a in C.ARMS}
    masks = dict.fromkeys(C.ARMS, np.array([False, True]))
    report = C.summarize(scores, masks, states, np.ones(48000, np.uint8), ticks)
    assert report["advance"] and report["arms"]["Shuffled"]["sustained"]
    assert report["arms"]["Ranked"]["failed"] == [44000]
    assert not report["arms"]["Ranked"]["sustained"]
