"""Task 00373. Check matched targets, temporal boundaries and conditional release."""
import numpy as np
import pytest

import peak_check as P


def test_peak_is_a_frame_mean_not_the_largest_pixel():
    x = np.zeros((32, 1, 2), np.uint8)
    x[6] = 255  # The destination at index seven is outside the test.
    x[7, 0, 0] = 120
    x[-1] = [60, 20]
    assert P.jumps(x)[0] == 60 and P.jumps(x)[-1] == 40
    assert P.distances(x) == (60., (255+60+40)/24)


def test_peaks_include_the_last_tick_but_no_future_frame():
    x = np.zeros((100, 1, 1), np.uint8)
    x[42+8] = 3
    x[42+31] = 3
    x[42+32] = 255
    tests = [dict(first=12, last=43, near=3.)]
    P.explain(x, tests)
    assert tests[0]["peak_ticks"] == [20, 21, 43]
    assert tests[0]["mean_near"] == 9/24


def test_one_jump_can_block_an_otherwise_smooth_isolated_request():
    frames = np.arange(63, dtype=np.uint8)[:, None, None]
    frames[-1] += 5
    s = dict(sums=np.eye(6, dtype=np.float32)[None, :4]*64,
             counts=np.full((1, 4), 64, np.int64), high=np.array([[0, 0, 64, 64]], np.int64),
             mapping=np.array([[0, 0, 1, 2]], np.uint8), chosen=np.full(31, 3, np.uint8))
    inputs = frames, np.eye(6)[[4, 5]*16], np.ones(32, bool), s, (0, 32)
    mean, _ = P.U.route(*inputs)
    peak, events = P.U.route(*inputs, measure=P.distances)
    assert events[0]["isolated"] and not events[0]["smooth"]
    assert P.compare(peak, mean) == dict(original_release=32, identical=False, changed_choices=1,
                                        changed_writes=1, first_difference=32)
    assert P.compare(peak, peak)["identical"]


def test_first_difference_cannot_precede_prior_release():
    old = dict(chosen=np.ones(3, int), writes=np.ones(3, int), cede=np.array([0, 0, 1], bool))
    new = dict(old, writes=np.zeros(3, int))
    with pytest.raises(ValueError, match="before"):
        P.compare(new, old)
