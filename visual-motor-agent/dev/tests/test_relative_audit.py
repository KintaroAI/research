"""Relative rescue requires a strong lead over every occupied rival."""
import numpy as np

import relative_audit as A


def test_floor_equality_and_low_error_rivals():
    scores = np.array([[.25, .50, -.1], [.26, .50, .1], [.1, .499, .05],
                       [.1, .6, .31], [.7, .3, .2], [.1, .7, .3]])
    high = np.array([False, True, True])
    np.testing.assert_array_equal(A.exception(scores, high), [1, 0, 0, 0, 0, 1])
    assert not A.exception(scores[:, 1:2], high[1:2]).any()


def test_no_cross_class_rescue_or_ordinary_admission_loss():
    scores = np.array([[.2, .65], [.2, .65], [.44, .7], [.62, .94]])
    flags = np.array([True, False, True, True])
    got = A.static(scores, flags, np.array([False, True]), np.array([.5, .9]))
    np.testing.assert_array_equal(got, [[1, 0, 1], [0, 0, 0], [1, 0, 0], [1, 1, 1]])


def test_read_only_change_counts_an_actual_different_destination():
    sums = np.eye(3)*100
    sums[2] = 0
    counts = np.array([100, 100, 0])
    high = np.array([0, 100, 0])
    mapping = np.array([0, 1, 255], np.uint8)
    points = np.array([[.2, .8, .56], [.41, .8, .44], [.1, .99, 0.], [.9, .1, .3]])
    np.testing.assert_array_equal(A.changed(sums, counts, high, mapping, points), [1, 0, 0, 0])
    assert not A.changed(sums, counts, high, np.array([0, 0, 255]), points).any()


def test_accepted_proposals_change_later_scores_without_changing_opening():
    opening = (np.eye(3, 4)*32, np.full(3, 32), np.array([0, 32, 0]), A.R.REFUSE)
    # The final query fails both opening tests. Earlier rescues move the
    # specialist toward it, so an uninterrupted run reaches the write gate.
    points = np.tile([.2, .8, .1, np.sqrt(.31)], (32, 1))
    points[-1] = [.42, .8, .1, np.sqrt(.1736)]
    flags = np.ones(32, bool)
    assert (A.route(points, flags, opening, .05, False) == A.R.REFUSE).all()
    assert A.route(points[-1:], flags[-1:], opening, .05, True)[0] == A.R.REFUSE
    expected = A.route(points, flags, opening, .05, True)
    assert (expected == 1).all()
    assert (opening[1] == 32).all()
    np.testing.assert_array_equal(opening[0], np.eye(3, 4)*32)
    prefix = np.full(31, A.R.REFUSE, np.uint8)
    writes = A.writers(expected, prefix, 3)
    assert (writes[:-1] == 3).all() and writes[-1] == 1
