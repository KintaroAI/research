"""Task 00334. Verify object eligibility, four-world scores and seam accounting."""
import numpy as np
import pytest

import fourth_check as C


def test_metric_distinguishes_displacement_miss_and_ineligible():
    ok = np.array([True, True, True, True, False])
    shift = np.array([[0, 2], [2, 1], [-1, -1], [0, 0], [0, 0]])
    gain = np.array([1, 1, 1, 0, 1])
    expected = [[1, 1, 0], [1, 0, 0], [1, 1, 0], [1, 0, 1], [0, 0, 0]]
    np.testing.assert_array_equal(C.flags_for(ok, shift, gain), expected)


def test_recount_at_target_eight_uses_each_image_and_the_selected_slot(monkeypatch):
    images = np.arange(8, dtype=np.uint8).reshape(8, 1, 1)
    targets = [[dict(ok=np.array([True, False])), dict(ok=np.array([True, True]))] for _ in range(4)]

    def locate(x, target):
        return np.zeros((len(x), 2), int), x[:, 0, 0]
    monkeypatch.setattr(C.M, "locate", locate)
    cache = {}
    data = C.detect(images, targets, cache)
    copied = C.totals(data)
    assert copied == dict(choice=[], ball=dict(n=4, hits=3, misses=1),
                          paddle=dict(n=8, hits=7, misses=1))
    other = C.detect(np.zeros_like(images), targets, cache)
    views = np.stack((data, other, other))
    ids = np.repeat([0, 1, 2], [4, 3, 1]).astype(np.uint8)
    selected = C.totals(views, ids)
    assert selected == dict(choice=[4, 3, 1], ball=dict(n=4, hits=1, misses=3),
                            paddle=dict(n=8, hits=3, misses=5))
    ids[-1] = 3
    with pytest.raises(ValueError):
        C.totals(views, ids)


def trial():
    def row(t):
        def court(hits):
            return dict(ball=dict(n=100, hits=hits, misses=20), paddle=dict(n=100, hits=40, misses=1))
        return dict(auto=dict(A=89, Discs=50, poison=63, D=88 if t == 0 else 86, joint=60),
                    forced=[{}, dict(D=89 if t == 0 else 87), {}],
                    extra=dict(Key=court(17 if not t else 19), Copy=court(16)))
    return {str(t): row(t) for t in C.SAVES}


def test_ball_must_improve_relative_to_both_baselines_and_each_late_tick():
    rows = trial()
    rows["12000"]["extra"]["Key"]["ball"]["hits"] = 5
    assert C.decisions(rows)["advance"]
    rows["28000"]["extra"]["Key"]["ball"]["hits"] = 18
    result = C.decisions(rows)
    assert result["failed"] == [28000] and result["retained"] and not result["learned"]
    assert rows["28000"]["failed"] == ["ball"]
    for row in rows.values():
        row["extra"]["Copy"]["ball"]["hits"] = 18
    assert C.decisions(rows)["learning_failed"] == list(C.SAVES[-7:])
    rows["0"]["extra"]["Copy"]["ball"]["hits"] = 16
    with pytest.raises(ValueError):
        C.decisions(rows)


def test_retention_failure_is_independent_of_ball_gain_and_collateral_drop():
    rows = trial()
    rows["3000"]["auto"]["A"] = 67
    rows["24000"]["auto"]["Discs"] = 45
    rows["32000"]["auto"]["D"] = 85.99
    rows["40000"]["forced"][1]["D"] = 86.99
    rows["48000"]["auto"]["joint"] = 59.99
    result = C.decisions(rows)
    assert result["learned"] and not result["retained"] and not result["advance"]
    assert result["retention_failed"] == [32000, 40000, 48000]
    assert result["worst_drop"]["A"] == dict(tick=3000, points=22)
    assert result["worst_drop"]["Discs"] == dict(tick=24000, points=5)


def test_court_can_train_the_motion_slot_before_a_switch():
    old = np.full(31, 2, np.uint8)
    proposals = np.r_[np.uint8(2), np.ones(C.N-1, np.uint8)]
    writes = C.A.masks(old, proposals)["Steady"]
    initial = np.zeros((3, 1)), None, np.zeros(3, int)
    states = {t: initial for t in C.SAVES}
    result = C.summarize(trial(), proposals == 1, proposals, writes, states, old[-1])
    assert result["proposals"] == [0, 47999, 1]
    assert result["writes"] == [0, 47968, 1]
    assert result["longest_pause"] == 31 and result["pauses"] == result["changes"] == 1
    assert result["longest_unfamiliar"] == 47999
