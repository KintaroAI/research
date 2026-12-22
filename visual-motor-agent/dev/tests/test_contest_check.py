"""Task 00345. Competing blocks, masks, promotion and credit."""
import numpy as np
import pytest
import torch

import contest_check as C


def test_rank_by_relative_share_ignore_interfaces_and_reverse_assignments():
    group = np.arange(1, 9, dtype=np.uint8)
    x = np.array([[1, 2, 2, 4, 6, 4, 1e7, 1e7], [1, 1, 2, 4, 1, 2, 1, 1]], np.float32)
    ratio, m = C.masks(group, x)
    np.testing.assert_allclose(ratio, np.array([1, 2, 1, 1, 6, 2])*11/19)
    assert ratio.dtype == np.float64
    np.testing.assert_array_equal(group[m["Ranked"][0]], [2, 5, 6])
    np.testing.assert_array_equal(group[m["Ranked"][2]], [1, 3, 4])
    assert m["Ranked"][1::2].all()
    np.testing.assert_array_equal(m["Ranked"], m["Reverse"][[2, 1, 0, 3]])
    x[0, 1] = 0
    with pytest.raises((ValueError, AssertionError)):
        C.masks(group, x)


def test_only_edited_values_and_moments_advance_one_common_clock(monkeypatch):
    v = np.array([11., 12., 13.], np.float32)
    m = np.array([[1., 2., 3.], [3., 1., 8.]], np.float32)
    ids = np.array([1, 2, 5])
    base = {"weights": torch.zeros(6)}
    def update(codec, net, base, ids, state, frames, lr):
        np.testing.assert_array_equal(base["weights"].numpy(), [0., 11., 0., 0., 0., 13.])
        np.testing.assert_array_equal(ids, [2])
        return state[0]+4, state[1]+2, np.zeros((4, 2))
    monkeypatch.setattr(C.P, "replay", update)
    state, _ = C.segment(None, None, base, ids, (v, m, 42), np.arange(35), np.array([False, True, False]))
    np.testing.assert_array_equal(state[0], [11., 16., 13.])
    np.testing.assert_array_equal(state[1], [[1., 4., 3.], [3., 3., 8.]])
    assert state[2] == 46 and v[1] == 12 and m[0, 1] == 2


def test_both_moments_frozen_across_promotion_and_temporary_writes():
    raw = np.repeat([0, 4, 2], [64, 1, 32]).astype(np.uint8)
    writes = np.array([2, 1, 2, 0, 3], np.uint8)[raw]
    mask = np.ones((4, 3), bool)
    mask[0] = [True, False, False]
    mask[2] = [False, True, False]
    def point(x, y):
        v = np.zeros((3, 3))
        v[2] = [x, y, 0]
        return v, np.repeat(v[:, None, :], 2, axis=1), np.zeros(3)
    ticks = (0, 64, 97)
    visible = {0: point(0, 0), 64: point(64, 0), 97: point(32, 32)}
    slow = {0: point(0, 0), 64: point(32, 0), 97: point(32, 0)}
    pending = {t: C.H.row(visible[t], 2) for t in ticks}
    args = (visible, slow, pending), raw, writes, mask, ticks
    C.protected(*args)
    for j in (0, 1):
        visible[97][1][2, j, 0] += 1
        with pytest.raises(AssertionError):
            C.protected(*args)
        visible[97][1][2, j, 0] -= 1
    slow[64][0][2, 2] += 1
    with pytest.raises(AssertionError):
        C.protected(*args)


def test_credit_requires_both_comparisons_seven_readings_and_floor_pass():
    def scores(food, a, poison):
        return {str(t): {"Key": {"pct": dict(Discs=food, A=a, poison=poison)}} for t in C.R.SAVES}
    reports = dict(Ranked=dict(proceed=True, sustained=True, rows=scores(61, 89, 59)),
                   Reverse=dict(proceed=False, sustained=True, rows=scores(60, 90, 60)))
    assert C.decision(reports, scores(60, 90, 60), C.R.SAVES)["advance"]
    assert not C.decision(reports, scores(60.1, 90, 60), C.R.SAVES)["advance"]
    assert not C.decision(reports, scores(60, 90, 60.1), C.R.SAVES)["advance"]
    reports["Ranked"]["sustained"] = False
    assert not C.decision(reports, scores(60, 90, 60), C.R.SAVES)["advance"]
    assert not C.decision(reports, {}, C.R.SAVES[:6])["advance"]
    reports["Ranked"]["proceed"] = False
    with pytest.raises((ValueError, AssertionError)):
        C.decision(reports, scores(60, 90, 60), C.R.SAVES)
