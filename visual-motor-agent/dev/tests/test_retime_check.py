import numpy as np
import pytest

import retime_check as R


def test_latest_five_and_censored_ends():
    x = np.array([np.repeat(np.arange(6), [6, 7, 5, 4, 9, 7]),
                  np.repeat([0, 1, 0, 1, 0], [1, 4, 16, 16, 1])], np.uint8)
    shown, valid, pos = R.exposures(x[:, :, None, None])
    assert valid.tolist() == [True, True]
    assert pos.tolist() == [[12, 13, 18, 22, 31], [0, 1, 5, 21, 37]]
    np.testing.assert_array_equal(shown[0, :, 0, 0], np.repeat([1, 2, 3, 4, 5], [6, 7, 7, 7, 5]))
    np.testing.assert_array_equal(shown[1, 24:, 0, 0], [1]*3+[0]*5)


def test_short_inner_run_or_insufficient_changes_use_last():
    x = np.array([np.repeat(np.arange(8), [4, 5, 6, 4, 5, 4, 3, 7]),
                  np.repeat(np.arange(4), [10, 10, 10, 8]), np.zeros(38)], np.uint8)
    frames = x[:, :, None, None]
    shown, valid, pos = R.exposures(frames)
    assert not valid.any() and (pos == -1).all()
    np.testing.assert_array_equal(shown, frames[:, 6:], strict=True)
    with pytest.raises(ValueError):
        R.exposures(frames[:, :-1])


def test_separate_writes_from_permanent_observations():
    keys = np.eye(3)
    ids = np.array([0, 1, 0, 1, 1, 2])
    flags = np.zeros(3, bool)
    trace, sums, dropped = R.path(keys, ids, flags, 2)
    assert trace["chosen"].tolist() == ids.tolist()
    assert trace["temporary"].tolist() == [False, True, False, True, False, True]
    assert trace["requests"].tolist() == [True, True, False, True, True, True]
    assert dropped == 2
    np.testing.assert_array_equal(sums, np.diag([2, 1, 0]))
    trace, sums, dropped = R.path(keys, ids, flags, 1)
    assert not trace["temporary"].any() and dropped == 0
    np.testing.assert_array_equal(sums, np.diag([2, 3, 1]))


def marks():
    flags = np.zeros((29, 2, 336), bool)
    flags[:, :, 112:224] = True
    flags[0, 1, 0] = True
    flags[8, 0, :10] = flags[8, 1, 0] = True
    return flags


def test_recognition_checks_all_worlds_and_both_clock_groups():
    assert R.recognition(marks())
    for i, row in ((1, 0), (8, 1), (14, 112), (28, 335)):
        x = marks()
        x[i, 1, row] ^= True
        assert not R.recognition(x)


def test_two_admission_floors_and_relative_error_budget():
    def row(mistakes):
        return dict(correct=[112-mistakes, 112, 112], passed=mistakes <= 1)

    results = [[[row(0) for _ in R.METHODS] for _ in range(6)] for _ in range(29)]
    for order in results[8]:
        order[0], order[-1] = row(4), row(2)
    result = R.decision(results, marks())
    assert result["passes"]["Retime Two"] == [48, 120]
    assert result["errors"]["Last One"] == [0, 24]
    assert result["advance"]
    results[8][0][0] = row(3)
    assert not R.decision(results, marks())["advance"]
    results[8][0][0] = row(10)
    results[7][0][-1] = row(2)
    assert not R.decision(results, marks())["advance"]
    results[7][0][-1], results[9][0][-1] = row(0), row(2)
    assert not R.decision(results, marks())["advance"]
