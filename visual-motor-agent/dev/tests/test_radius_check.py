"""Task 00313. Test the motion splice, causal preference and held-out decision."""
import numpy as np
import pytest

import radius_check as R


def test_splice_before_first_eligible_onset_uses_block_in_order():
    first = np.arange(16, dtype=np.uint8)
    discs = np.broadcast_to(np.arange(2, dtype=np.uint8)[:, None, None, None], (2, 500, 64, 64))
    record, ids, frames = R.film(33, first, discs)
    t = record["cut"]
    assert 1200 <= t < 1312 and frames.shape == (3500, 64, 64)
    assert (frames[t:t+500] == 1).all()
    assert len(np.unique(ids[t:t+500], axis=0)) == 500
    assert ids[t:t+500].min() > 15
    labels = record["labels"]
    assert np.all(labels[t:t+500] == 1)
    before = np.delete(labels, np.s_[t:t+500])
    onsets = R.H.changes(before)
    assert t == onsets[onsets >= 1200][0]
    np.testing.assert_array_equal(np.delete(frames, np.s_[t:t+500], axis=0),
                                  R.C.pixels(record["pages"][(record["phase"]+np.arange(3000))//7]))


def test_equal_radii_reduce_to_guard_and_preference_resets_between_films():
    scores = np.array([[.1, .5, .7], [.1, .74, .7], [.1, .76, .7], [.1, .7, .7]])
    guard, adjusted, ratio, nearest = R.routes(scores, np.full(3, .125))
    for path in (guard, adjusted, ratio):
        np.testing.assert_array_equal(path, [2, 2, 1, 1])
    np.testing.assert_array_equal(nearest, [2, 1, 1, 1])
    assert (R.routes(scores[1:], np.full(3, .125))[:, 0] == 1).all()


def test_log_term_rewards_compact_group_near_center():
    radius = np.array([.01, .1, .2])
    scores = np.array([[.99, .0, .99], [.90, .0, .90]])
    np.testing.assert_array_equal(R.routes(scores, radius),
                                  [[0, 0], [0, 2], [2, 2], [0, 0]])
    with pytest.raises(ValueError):
        R.routes(scores, radius*0)


def test_mixed_counts_at_decision_not_target_and_streak_resets():
    labels = np.repeat(np.arange(3, dtype=np.uint8), 70)
    choices = labels[23:-8].copy()
    row = R.metrics([(labels, choices)])
    assert row["pure"] == np.diag([39, 39, 39]).tolist()
    assert row["mixed"] == np.diag([8, 31, 23]).tolist()
    assert row["passed"] and row["lags"] == [0, 0] and row["changes"] == 2
    choices[35:73] = 2
    row = R.metrics([(labels, choices)])
    assert row["errors"] == 7 and row["longest"] == 4
    assert row["lags"] == [26, 0] and not row["passed"]


def test_truncation_and_pooling_do_not_join_films():
    labels = np.zeros(100, np.uint8)
    labels[-15:] = 2
    path = labels[23:-8].copy()
    row = R.metrics([(labels, path)]*2)
    assert row["lags"] == [-1, -1] and row["unresolved"] == 2
    assert row["changes"] == 2 and not row["passed"]
    labels = np.zeros(131, np.uint8)
    path = np.zeros(100, np.uint8)
    path[-1] = 2
    row = R.metrics([(labels, path), (labels, path[::-1])])
    assert row["passed"] and row["longest"] == 1 and row["errors"] == 2


def test_half_reduction_is_pooled_but_safety_applies_per_fresh_group():
    def counts(g, r, ok=True):
        return dict(Guard=dict(errors=g), Radius=dict(errors=r, passed=ok))

    results = dict(Develop=counts(0, 99, False), Rapid=counts(3, 0), Three=counts(1, 2))
    assert R.decision(results)
    results["Three"] = counts(1, 2, False)
    assert not R.decision(results)
    results["Three"] = counts(1, 3)
    assert not R.decision(results)
    results["Rapid"] = results["Three"] = counts(0, 0)
    assert not R.decision(results)
