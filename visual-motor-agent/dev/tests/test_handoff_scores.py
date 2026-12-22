"""Window accounting and switch timing for continuous routing."""
import numpy as np
import pytest

import handoff_scores as H


def stream(*lengths):
    labels = np.repeat(np.array([2*(i%2) for i in range(len(lengths))], np.uint8), lengths)
    path = labels[23:-8]
    choices = np.stack((path, path, np.full_like(path, path[0]), path))
    choices[3, labels[:-31] != labels[31:]] = 3
    return labels, np.eye(3)[path], choices


def test_onset_position_and_signalled_skip():
    rows = H.score(*stream(48, 72))
    r = rows["Guard"]
    assert r["correct"] == r["total"] == [17, 41]
    assert r["mixed"] == [[0, 0, 1, 0]]*23 + [[1, 0, 0, 0]]*8
    assert r["lags"] == [0] and r["changes"] == 1 and r["passed"]
    s = rows["Signalled"]
    assert s["mixed"] == [[0, 0, 0, 1]]*31
    assert s["lags"] == [23] and s["changes"] == 0
    assert rows["Hold"]["longest"] == 41 and rows["Hold"]["lags"] == [-1]


def test_recovery_requires_eight_and_never_crosses_the_end():
    # Eight decisions remain from the last onset to the final usable decision.
    assert H.score(*stream(48, 16))["Guard"]["lags"] == [0]
    for length in (15, 8, 1):
        r = H.score(*stream(48, length))["Guard"]
        assert r["lags"] == [-1] and r["switches"] == r["unresolved"] == 1
        assert r["within31"] == r["within100"] == 0 and not r["passed"]
        assert np.sum(r["mixed"]) == length
    labels, scores, paths = stream(48, 56, 56)
    paths[1, 48-23:104-23-7] = 0  # Only the final seven decisions in A are correct.
    assert H.score(labels, scores, paths)["Guard"]["lags"] == [-1, 0]


def test_mixed_breaks_incorrect_run_and_distractor_is_counted():
    labels, scores, paths = stream(48, 72)
    paths[1, 12:51] = 1
    r = H.score(labels, scores, paths)["Guard"]
    assert r["longest"] == 5 and r["correct"] == [12, 38]
    assert r["changes"] == 2 and r["lags"] == [26]
    assert r["mixed"] == [[0, 1, 0, 0]]*31


def test_cutoffs_are_inclusive_and_count_unresolved_switches():
    def summary(correct=(99, 99), longest=8, lags=None):
        return H.summarize(list(correct), [100, 100], longest, [], 0, lags or [31]*19+[-1])
    assert summary()["passed"]
    assert not summary((98, 100))["passed"]
    assert not summary(longest=9)["passed"]
    r = summary(lags=[31]*18+[32, 100, 101, -1])
    assert not r["passed"] and r["within31"] == 18 and r["within100"] == 20


def test_pool_preserves_board_boundaries_and_missing_rules():
    labels, scores, paths = stream(40)
    a = H.score(labels, scores, paths)["Guard"]
    b = H.score(2-labels, scores[:, ::-1], 2-paths)["Guard"]
    assert a["passed"] and b["passed"] and a["total"] == [9, 0]
    c = H.score(*stream(48, 72))["Signalled"]
    d = H.score(*stream(48, 7))["Guard"]
    row = H.pool([a, b, c, d])
    assert row["total"] == row["correct"] == [43, 50]
    assert row["changes"] == 0 and row["lags"] == [23, -1]
    assert row["switches"] == 2 and not row["passed"]
    assert np.sum(row["mixed"]) == 38


def test_reject_incorrect_skip_and_two_switches_per_window():
    for policy, index in ((0, 18), (3, 0), (3, 18)):
        labels, scores, paths = stream(48, 72)
        paths[policy, index] = 3 if paths[policy, index] != 3 else 0
        with pytest.raises(ValueError, match="Signalled"):
            H.score(labels, scores, paths)
    with pytest.raises(ValueError, match="Two changes"):
        H.score(*stream(48, 12, 48))
