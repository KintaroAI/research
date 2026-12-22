"""Task 00322. Exercise opening delays, fallback choices, and the paired decision."""
import numpy as np
import pytest

import patience_check as C


def route(labels, flags, wait):
    keys = np.eye(3)[labels]
    return C.assign(keys, np.arange(len(keys)), np.array(flags, bool), wait)


def test_first_opens_immediately_and_flag_changes_do_not_restart_requests():
    record, row = route([0]*6+[1]*3, [0]*6+[1, 0, 1], 3)
    np.testing.assert_array_equal(record["chosen"], [0]*8+[1])
    np.testing.assert_array_equal(np.flatnonzero(record["request"]), [0, 6, 7, 8])
    np.testing.assert_array_equal(np.flatnonzero(record["held"]), [6, 7])
    np.testing.assert_array_equal(record["sums"], [[6, 2, 0], [0, 1, 0], [0, 0, 0]])
    assert row == dict(requests=4, held=2, counts=[8, 1, 0], high=[1, 1, 0])


def test_interruption_resets_streak_and_new_slot_only_gets_one_example():
    ids = [0]*8+[1, 0, 1, 1, 1]
    record, row = route(ids, ids, 3)
    np.testing.assert_array_equal(np.flatnonzero(record["held"]), [8, 10, 11])
    np.testing.assert_array_equal(np.flatnonzero(record["chosen"]), [12])
    assert row["counts"] == [12, 1, 0] and row["high"] == [3, 1, 0]


def test_deferred_writes_can_change_majority_and_stop_new_requests():
    record, row = route([0]*5, [0, 1, 1, 1, 1], 3)
    np.testing.assert_array_equal(record["request"], [True, True, True, False, False])
    assert not record["chosen"].any()
    assert row["high"] == [4, 0, 0] and row["held"] == 2
    with pytest.raises(ValueError):
        route([0], [0], 0)


def test_compatibility_precedes_hysteresis_and_ties_favor_familiar():
    x = np.array([.70, .71, 0.])
    x /= np.linalg.norm(x)
    sums, counts = np.diag([2., 1., 0.]), np.array([2, 1, 0])
    high = np.array([1, 1, 0])
    assert C.fallback(x, False, sums, counts, high, 1) == 0
    assert C.fallback(x, True, sums, counts, high, 0) == 1
    high[1] = 0
    assert C.fallback(x, True, sums, counts, high, 0) == 0
    assert C.fallback(np.eye(3)[1], True, sums, counts, high, 0) == 1


def test_one_matches_last_on_reordered_keys_and_full_capacity_is_not_a_request():
    rng = np.random.default_rng(9)
    keys = rng.normal(size=(50, 8))
    keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    indices = np.roll(np.arange(50), 7)
    flags = rng.random(50) > .5
    actual, detail = C.assign(keys, indices, flags, 1)
    path, totals = C.U.recruit(keys, indices, flags)
    np.testing.assert_array_equal(path, actual["chosen"])
    np.testing.assert_array_equal(totals, actual["sums"])
    assert detail["requests"] == 3 and detail["held"] == 0


def test_lag_keys_include_final_wrapped_clips_and_match_explicit_site_products():
    clips = np.random.default_rng(15).normal(size=(67, 64, 4, 4)).astype(np.float32)
    keys = C.features(clips)
    last = clips[[66, 3, 7, 11, 15, 19]].astype(float).reshape(6, 64, 16)
    last -= last.mean((0, 2), keepdims=True)
    outer = sum(a @ b.T for a, b in zip(last[:-1], last[1:]))
    np.testing.assert_allclose(keys[-1], (outer/np.linalg.norm(outer)).ravel(), atol=1.e-14)


def test_sixteen_must_pass_both_and_one_must_fail_at_least_one():
    def result(one, primary):
        rows = [{k: dict(passed=True) for k in C.METHODS} for _ in range(2)]
        rows[0]["One"]["passed"] = one
        rows[1]["Sixteen"]["passed"] = primary
        return C.decision(rows)["advance"]
    assert result(False, True)
    assert not result(True, True)
    assert not result(False, False)
