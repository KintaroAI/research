import numpy as np
import pytest

import livefive
import liveonce
import strideeight as policy


def test_contiguous_targets_and_equal_writers():
    assert policy.Router is liveonce.Router
    ends = livefive.times(48000, policy.STRIDE)
    np.testing.assert_array_equal(ends[::2], livefive.times(48000, 16))
    np.testing.assert_array_equal((ends[:, None]-np.arange(7, -1, -1)).ravel(),
                                  np.arange(25, 48001))
    errors = np.random.default_rng(5).random((5997, 5, 2), dtype=np.float32)
    picks, writes = policy.decisions("Quarter", errors, 8, 48000)
    trace = dict(chosen=picks, active=np.r_[0, picks[:-1]], scores=errors, writes=writes,
                 losses=np.zeros((47969, 2), np.float32))
    trace["losses"][::8] = errors[np.arange(len(ends)), picks]
    paired, subset = policy.shared(trace, ends)
    np.testing.assert_array_equal(subset, ends[::2])
    np.testing.assert_array_equal(paired["active"][1:], picks[1::2])
    trace["losses"][8, 1] += 1
    with pytest.raises(AssertionError):
        policy.shared(trace, ends)
