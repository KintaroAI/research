"""Task 00359. Verify inherited eligibility, new evidence and changed read accounting."""
import numpy as np

import intact_check as I


def initial():
    return dict(sums=np.eye(4, dtype=np.float32)[None]*64, counts=np.full((1, 4), 64, np.int64),
                high=np.array([[0, 64, 64, 64]], np.int64), mapping=np.array([[3, 0, 1, 2]], np.uint8),
                chosen=np.ones(31, np.uint8))


def test_eligibility_carries_but_no_inherited_key_buffer():
    x = np.eye(4)[[1]*65]
    record = I.route(x, np.ones(65, bool), initial(), (0, 1, 32, 63, 64, 65))
    np.testing.assert_array_equal(record["writes"], np.zeros(65))
    np.testing.assert_array_equal(record["counts"][:, 1], [64, 64, 64, 64, 96, 96])
    np.testing.assert_array_equal(record["work"][:, 1], [0, 1, 0, 31, 0, 1])
    np.testing.assert_array_equal(record["pending"][:, 1], [0, 0, 32, 32, 32, 32])
    np.testing.assert_array_equal(np.flatnonzero(record["incorporated"]), np.arange(32))
    assert record["high"][-1, 1] == 96 and record["promoted"][63]


def test_interruption_at_last_step_discards_both_sums():
    x = np.eye(4)[[1]*63+[2]*95]
    record = I.route(x, np.ones(len(x), bool), initial(), (0, 63, 64, 94, 95, 158))
    np.testing.assert_array_equal(record["age"], [0, 63, 0, 0, 1, 64])
    np.testing.assert_array_equal(record["counts"][-1], [64, 64, 96, 64])
    assert (record["writes"][63:94] == 3).all()
    np.testing.assert_array_equal(record["sums"][-1], np.diag([64, 64, 96, 64]))
    np.testing.assert_array_equal(np.flatnonzero(record["incorporated"]), np.arange(94, 126))


def test_failure_to_write_never_promotes_or_consumes_a_key():
    x = np.eye(4)[[0, 1, 2, 3]*50]
    record = I.route(x, x[:, 0] == 0, initial(), (0, len(x)))
    assert (record["writes"] == 3).all()
    assert not record["promoted"].any() and not record["work"].any()
    np.testing.assert_array_equal(record["sums"][0], record["sums"][1])


def test_route_difference_can_help_pairs_while_losing_other_cells():
    d = np.zeros((896, 16), np.uint8)
    f = d.copy()
    f[:, :3] = 1
    alternative = f.copy()
    alternative[0, 3:] = 1
    slots = [dict(F=(None, x), D=(None, d)) for x in (d, alternative)]
    old = {w: np.zeros(896, int) for w in I.WORLDS}
    keys = dict(old, F=np.r_[1, np.zeros(895, int)])
    metrics = I.contrast(dict(Key=dict(DF=3, pct={})), dict(Key=dict(DF=0, pct={})), keys, old,
                         slots, dict(D=d, F=f))
    assert metrics["queries"]["F"] == 1 and metrics["gained"] == 3
    assert metrics["lost"] == 13 and metrics["paired_lost"] == 0 and metrics["paired_gained"] == 3
